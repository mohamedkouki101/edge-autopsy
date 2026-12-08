"""P9 H2 (ROADMAP): the pre-registered verdicts (PREREG §8, §10), applied mechanically.

Primary = XGBoost, expanding, long-only top quintile, 10 bps/side. Inputs: the logged rows and
their daily files; the hold-out T1 table (DSR, deflated with the dev trials, P9 Task 3) and
the dev summary (PBO, H4). Thresholds are written here once, as in PREREG §8; nothing is
tuned. H6 (ETF replication) waits for P10. `markdown` is the whole of results/VERDICTS.md.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from edge_autopsy.reports.tables import _paths, break_even_vs
from edge_autopsy.stats.bootstrap import sharpe_diff_ci

PRIMARY_LABEL = "xgb (expanding)"
IC_T_BAR, HLZ_T_BAR, DSR_BAR, PBO_BAR, BREAK_EVEN_BAR = 2.0, 3.0, 0.95, 0.5, 10.0


def _one(rows, **match) -> dict:
    hit = [r for r in rows if all(_get(r, k) == v for k, v in match.items())]
    if len(hit) != 1:
        raise ValueError(f"need exactly one row with {match}, found {len(hit)}")
    return hit[0]


def _get(r: dict, key: str):
    if key == "scheme":
        return r["split"].get("scheme")
    if key == "ablation":
        return r.get("ablation")
    return r.get(key)


def _net(root, r: dict, rf: pd.Series) -> pd.Series:
    lo, hi = r["split"]["eval"]
    return pd.read_parquet(Path(root) / r["results_path"] / "daily.parquet")["net"].loc[lo:hi]


def _verdict(ok: bool) -> str:
    return "PASS" if ok else "FAIL"


def evaluate(rows, root, rf, ho_table: pd.DataFrame, dev_summary: dict, reps: int, seed: int):
    dev_x = _one(rows, phase="dev", model="xgb", scheme="expanding", ablation=None)
    x = _one(rows, phase="holdout", model="xgb", scheme="expanding")
    mom = _one(rows, phase="holdout", model="momentum_12_1")
    b0 = _one(rows, phase="holdout", model="equal_weight_bh")
    xn, mn, bn = (_net(root, r, rf) for r in (x, mom, b0))
    rfe = rf.reindex(xn.index)
    hs = []

    dev_t, ho_ic, ho_t = (
        dev_x["metrics"]["ic_t_nw"],
        x["metrics"]["ic_mean"],
        x["metrics"]["ic_t_nw"],
    )
    hs.append({
        "id": "H1", "hypothesis": "XGBoost forecasts: mean weekly rank IC > 0",
        "threshold": f"dev NW t > {IC_T_BAR:g} and hold-out IC > 0",
        "evidence": f"dev NW t = {dev_t:.2f}; hold-out IC = {ho_ic:.4f} (NW t {ho_t:.2f})",
        "verdict": _verdict(dev_t > IC_T_BAR and ho_ic > 0),
        "hlz": f"HLZ t > {HLZ_T_BAR:g} reading: dev {'yes' if dev_t > HLZ_T_BAR else 'no'}, "
               f"hold-out {'yes' if ho_t > HLZ_T_BAR else 'no'}",
    })  # fmt: skip

    d2 = sharpe_diff_ci(xn, mn, rfe, reps=reps, seed=seed)
    hs.append({
        "id": "H2", "hypothesis": "XGBoost net Sharpe > B3 momentum net Sharpe",
        "threshold": "paired stationary-bootstrap 95 % CI of the difference excludes 0 (> 0)",
        "evidence": f"diff {d2['estimate']:+.3f} [{d2['lo']:+.3f}, {d2['hi']:+.3f}]",
        "verdict": _verdict(d2["lo"] > 0),
        "estimate": d2["estimate"], "lo": d2["lo"], "hi": d2["hi"],
    })  # fmt: skip

    d3 = sharpe_diff_ci(xn, bn, rfe, reps=reps, seed=seed)
    t = ho_table.set_index("label").loc[PRIMARY_LABEL]
    dsr, dsr_c = float(t["dsr_n_fits"]), float(t["dsr_n_configs"])
    hs.append({
        "id": "H3", "hypothesis": "XGBoost net Sharpe > B0 buy-and-hold net Sharpe",
        "threshold": f"paired CI excludes 0 (> 0) and DSR >= {DSR_BAR:g} (N = all logged trials)",
        "evidence": f"diff {d3['estimate']:+.3f} [{d3['lo']:+.3f}, {d3['hi']:+.3f}]; DSR "
                    f"{dsr:.3f} (N_fits = {dev_summary['N_fits']}; N_configs = "
                    f"{dev_summary['N_configs']} reading: {dsr_c:.3f})",
        "verdict": _verdict(d3["lo"] > 0 and dsr >= DSR_BAR),
        "estimate": d3["estimate"], "lo": d3["lo"], "hi": d3["hi"], "dsr": dsr,
    })  # fmt: skip

    pbo = float(dev_summary["pbo"])
    hs.append({
        "id": "H4", "hypothesis": "Not overfit: PBO < 0.5 across the logged configuration set",
        "threshold": f"CSCV, 16 blocks, dev OOS; PBO < {PBO_BAR:g}",
        "evidence": f"PBO = {pbo:.3f} (dev)", "verdict": _verdict(pbo < PBO_BAR),
        "estimate": pbo,
    })  # fmt: skip

    be = break_even_vs(_paths(root, x), _paths(root, b0), rfe)
    hs.append({
        "id": "H5", "hypothesis": "Survives costs: break-even cost >= 10 bps/side",
        "threshold": f"point estimate vs B0 >= {BREAK_EVEN_BAR:g} bps/side",
        "evidence": f"break-even = {be:.1f} bps/side", "verdict": _verdict(be >= BREAK_EVEN_BAR),
        "estimate": be,
    })  # fmt: skip

    hs.append({
        "id": "H6", "hypothesis": "Replicates: same sign of net active return on the 9 ETFs",
        "threshold": "point estimate + CI reported (ETF hold-out 2017+)",
        "evidence": "ETF pipeline runs in P10", "verdict": "PENDING (P10)",
    })  # fmt: skip

    ok = {h["id"]: h["verdict"] == "PASS" for h in hs}
    strategy = ok["H1"] and ok["H3"] and ok["H5"]
    outcome = "positive" if strategy else "negative" if d3["hi"] < 0 else "null"
    reasons = []  # PREREG §10: name every clause that failed, and only those
    if not ok["H1"]:
        reasons.append("H1 fails (no forecasting signal by the pre-registered bar)")
    ci = f"[{d3['lo']:+.3f}, {d3['hi']:+.3f}]"
    if d3["hi"] < 0:
        reasons.append(f"the net Sharpe is below B0 (CI of the difference {ci} excludes 0)")
    elif d3["lo"] <= 0:
        reasons.append(f"the net Sharpe CI vs B0 {ci} includes 0")
    if dsr < DSR_BAR:
        reasons.append(f"DSR {dsr:.3f} < {DSR_BAR:g}")
    if not ok["H5"]:
        reasons.append(f"break-even {be:.1f} bps < {BREAK_EVEN_BAR:g} bps/side")
    return {"hypotheses": hs, "has_signal": ok["H1"], "is_strategy": strategy,
            "outcome": outcome, "reasons": reasons, "eval": x["split"]["eval"],
            "run_id": x["run_id"]}  # fmt: skip


def markdown(v: dict) -> str:
    lo, hi = v["eval"]
    plain = {
        "positive": "XGBoost passed H1, H3 and H5 on the hold-out: by the pre-registered rules "
        "it is a strategy.",
        "null": "Null result: XGBoost is not a strategy by the pre-registered rules: "
        + "; ".join(v["reasons"])
        + ".",
        "negative": "Negative result: XGBoost is not a strategy: " + "; ".join(v["reasons"]) + ".",
    }[v["outcome"]]
    lines = [
        "# Verdicts (PREREGISTRATION §8, applied mechanically)",
        "",
        f"Hold-out {lo} .. {hi}; primary XGBoost (expanding), long-only top quintile, 10 bps/side;"
        f" run `{v['run_id']}`. Generated by `tasks.py holdout-report`; do not edit by hand.",
        "",
        f"**{plain}**",
        "",
        "| ID | Hypothesis | Pass threshold | Evidence | Verdict |",
        "|---|---|---|---|---|",
    ]
    lines += [f"| {h['id']} | {h['hypothesis']} | {h['threshold']} | {h['evidence']} | "
              f"**{h['verdict']}** |" for h in v["hypotheses"]]  # fmt: skip
    sig = "has a signal (H1 passes)" if v["has_signal"] else "has no signal (H1 fails)"
    strat = "is a strategy" if v["is_strategy"] else "is not a strategy"
    lines += [
        "",
        f"- PREREG §8 reading: XGBoost {sig} and {strat} (H1, H3 and H5 must all pass).",
        f"- {v['hypotheses'][0]['hlz']} (stricter reading, reported alongside).",
        "- H4 is judged on dev OOS; H6 is decided in P10 (ETF replication).",
        "",
    ]
    return "\n".join(lines)
