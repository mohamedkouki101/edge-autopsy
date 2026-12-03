"""P8 result tables (PLAN §10): T4 ablations, T5 cost / borrow / lag / rebalance-day
sensitivity, T6 regimes, T7 factor attribution. Built from experiments.jsonl and the saved
daily / score files only; every daily file is checked against its logged net Sharpe and every
recomputed IC against its logged IC.

Headline strategies (T6, T7): B0, B3 momentum, ridge (expanding), the primary XGBoost
(expanding) and the LSTM (expanding) as its 5-seed-average portfolio (P8-2). The LSTM's weekly
IC is the mean over seeds of the seeds' weekly ICs.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd

from edge_autopsy.metrics import rank_ic, sharpe
from edge_autopsy.reports.tables import _dev_rows, break_even_vs
from edge_autopsy.stats.bootstrap import DEFAULT_REPS, sharpe_diff_ci

HEADLINE = (  # (name, model, scheme)
    ("B0 equal weight", "equal_weight_bh", "none (rule)"),
    ("B3 momentum", "momentum_12_1", "none (rule)"),
    ("Ridge (expanding)", "ridge", "expanding"),
    ("XGBoost primary (expanding)", "xgb", "expanding"),
    ("LSTM (expanding, seed average)", "lstm", "expanding"),
)
PRIMARY = ("xgb", "expanding")
DESCRIPTIONS = {
    "A1": "rolling 10-year window instead of expanding",
    "A2": "quarterly refit (every 13 rebalances) instead of annual",
    "A3": "momentum features dropped (ret_63, ret_126, ret_252, mom_12_1)",
    "A4": "market-level features dropped (mkt_ret_21, mkt_vol_21, disp_21)",
    "A5": "inverse 63-day-vol weights instead of equal",
    "A6": "buy/hold band (enter rank <= 10, exit rank > 15)",
    "A7": "long-short (top vs bottom quintile, borrow 25 bps/yr)",
    "A8": "raw label as target instead of demeaned",
    "A9": "fairness: sequence architecture vs history",
    "A10": "top tercile instead of top quintile",
    "S-lag0": "execution lag 0 (fill at the signal close): INFEASIBLE reference",
    "S-lag2": "execution lag 2 days",
    "S-wed": "rebalance on Wednesday instead of Friday",
}
BORROW_GRID = (0, 25, 100, 300)
# Pre-registered ablations with no defined result (ruling 2026-12-03, Kouki): reported, never
# given a number. Evidence: results/ablations/A8_degenerate_tuning.jsonl.
DEGENERATE = {
    "A8": "degenerate: on the raw label the early-stopped trees split mostly on the 3 "
    "date-level market features (median 84 % of splits), so in 21 of 36 inner fits every "
    "industry gets the same score; no config has a defined inner rank IC in fold 1 (test "
    "1980) and the pre-registered tuner refuses. Without demeaning, XGBoost learns market "
    "timing, not a cross-sectional ranking. No Sharpe: it would come from the name tie-break.",
}


def _rows(log_path, phase="dev") -> list[dict]:
    return _dev_rows(Path(log_path), phase, ablations=True)


def _pick(rows, model, scheme=None, ablation=None) -> list[dict]:
    return [
        r for r in rows
        if r["model"] == model and r.get("ablation") == ablation
        and (scheme is None or r["split"].get("scheme") == scheme)
    ]  # fmt: skip


def daily(root, r: dict, rf: pd.Series) -> pd.DataFrame:
    lo, hi = r["split"]["eval"]
    d = pd.read_parquet(Path(root) / r["results_path"] / "daily.parquet").loc[lo:hi]
    logged = r["metrics"].get("sharpe_net")
    if logged is not None and not math.isclose(
        sharpe(d["net"], rf.reindex(d.index)), logged, rel_tol=1e-9, abs_tol=1e-12
    ):
        raise ValueError(f"run {r['run_id']}: logged sharpe_net does not match its daily file")
    return d


def _avg(frames: list[pd.DataFrame]) -> pd.DataFrame:
    return sum(frames) / len(frames)


def weekly_ic(root, r: dict, labels: pd.Series, score=None) -> pd.Series:
    """Weekly rank IC of a run from its saved scores (or `score`, a date x asset frame for a
    rule), checked against the logged mean IC."""
    if score is None:
        score = pd.read_parquet(Path(root) / r["results_path"] / "scores.parquet")
    pred = score.rename_axis(index="date", columns="asset").stack(future_stack=True).dropna()
    lo, hi = r["split"]["eval"]
    ic = rank_ic(pred, labels).loc[lo:hi]
    logged = r["metrics"].get("ic_mean")
    if logged is not None and not math.isclose(float(ic.mean()), logged, rel_tol=1e-9):
        raise ValueError(f"run {r['run_id']}: recomputed IC {ic.mean()} != logged {logged}")
    return ic


def headline(log_path, root, rf, labels, rule_scores: dict | None = None):
    """(daily net series, weekly IC series or None) per headline strategy."""
    rows = [r for r in _rows(log_path) if r.get("ablation") is None]
    series, ics = {}, {}
    for name, model, scheme in HEADLINE:
        rs = _pick(rows, model, scheme)
        if not rs:
            raise ValueError(f"no dev row for {name} ({model}, {scheme})")
        series[name] = _avg([daily(root, r, rf)["net"] for r in rs])
        if model == "equal_weight_bh":
            ics[name] = None
        elif scheme.startswith("none"):
            sc = (rule_scores or {}).get(model)
            ics[name] = None if sc is None else weekly_ic(root, rs[0], labels, score=sc)
        else:
            ics[name] = _avg([weekly_ic(root, r, labels) for r in rs])
    return series, ics


def _summary(root, rs: list[dict], rf, b0: dict | None) -> dict:
    frames = [daily(root, r, rf) for r in rs]
    d = _avg(frames)
    rfe = rf.reindex(d.index)
    traded = d["traded"] if "traded" in d else d["gross"] * 0.0
    cost = d["cost"] if "cost" in d else d["gross"] * 0.0
    path = {"gross": d["gross"], "traded": traded, "borrow": d["gross"] - d["net"] - cost}
    m = [r["metrics"] for r in rs]
    mean = lambda k: float(np.mean([x[k] for x in m])) if m[0].get(k) is not None else np.nan  # noqa: E731
    return {
        "n_seeds": len(rs),
        "ic_mean": mean("ic_mean"),
        "ic_t_nw": mean("ic_t_nw"),
        "sharpe_gross": sharpe(d["gross"], rfe),
        "sharpe_net": sharpe(d["net"], rfe),
        "turnover_ann": mean("turnover_ann"),
        "break_even_bps": None if b0 is None else break_even_vs(path, b0, rfe),
        "_net": d["net"],
    }


def _b0_path(root, rows, rf) -> dict | None:
    b = _pick(rows, "equal_weight_bh")
    if not b:
        return None
    d = daily(root, b[-1], rf)
    return {"gross": d["gross"], "traded": d["traded"], "borrow": d["gross"] - d["net"] - d["cost"]}


def _diff(row, base_net, rf, reps, seed):
    d = sharpe_diff_ci(row.pop("_net"), base_net, rf.reindex(base_net.index), reps=reps, seed=seed)
    row.update(diff=d["estimate"], diff_lo=d["lo"], diff_hi=d["hi"])
    return row


def ablation_table(log_path, root, rf, reps: int = DEFAULT_REPS, seed: int = 0) -> pd.DataFrame:
    """T4: each pre-registered ablation against its comparator (paired net-Sharpe diff CI).
    A1-A8, A10: vs the primary XGB (expanding). A9: vs the LSTM (expanding) seed average."""
    rows = _rows(log_path)
    b0 = _b0_path(root, rows, rf)
    prim = _summary(root, _pick(rows, *PRIMARY), rf, b0)
    lstm = _summary(root, _pick(rows, "lstm", "expanding"), rf, b0)
    out = [{"id": "base", "variant": "XGBoost primary (expanding)", "vs": "—", **prim}]
    entries = [("A1", "xgb (rolling)", _pick(rows, "xgb", "rolling"), "primary")]
    logged = {r["ablation"] for r in rows if r.get("ablation", "").startswith("A")}
    if clash := sorted(logged & set(DEGENERATE)):
        raise ValueError(f"{clash} is recorded as degenerate but has logged rows")
    ids = sorted((logged | set(DEGENERATE)) - {"A9"}, key=lambda a: int(a[1:]))
    for a in ids:
        if a in DEGENERATE:
            entries.append((a, f"xgb [{a}] degenerate", None, "degenerate"))
            continue
        entries.append((a, f"xgb [{a}]", [r for r in rows if r.get("ablation") == a], "primary"))
    entries.append(("A9", "LSTM L 4/12 (reference)", _pick(rows, "lstm", "expanding"), None))
    for model, label in (("lstm_l1", "LSTM L = 1"), ("mlp", "MLP"), ("xgb_lag4", "XGB 4 lags")):
        entries.append(("A9", label, _pick(rows, model, ablation="A9"), "lstm"))
    for a, label, rs, vs in entries:
        if vs == "degenerate":
            out.append({"id": a, "variant": f"{label}: {DESCRIPTIONS[a]}", "vs": "XGB primary",
                        "note": DEGENERATE[a]})  # fmt: skip
            continue
        if not rs:
            continue
        row = {"id": a, "variant": f"{label}: {DESCRIPTIONS.get(a, '')}".rstrip(": "),
               "vs": {"primary": "XGB primary", "lstm": "LSTM L 4/12", None: "—"}[vs],
               **_summary(root, rs, rf, b0)}  # fmt: skip
        if vs is None:
            row.pop("_net")
            row.update(diff=np.nan, diff_lo=np.nan, diff_hi=np.nan)
        else:
            _diff(row, (prim if vs == "primary" else lstm)["_net"], rf, reps, seed)
        out.append(row)
    out[0].pop("_net")
    out[0].update(diff=np.nan, diff_lo=np.nan, diff_hi=np.nan)
    return pd.DataFrame(out)


def sensitivity_table(log_path, root, rf, reps: int = DEFAULT_REPS, seed: int = 0) -> pd.DataFrame:
    """T5 (lag / rebalance day): each S-* row against the same model at lag 1, Friday."""
    rows = _rows(log_path)
    b0 = _b0_path(root, rows, rf)
    base = {"xgb": _pick(rows, *PRIMARY), "momentum_12_1": _pick(rows, "momentum_12_1")}
    out = []
    for model, rs in base.items():
        if not rs:
            continue
        ref = _summary(root, rs, rf, b0)
        out.append({"sensitivity": "base (lag 1, Friday)", "model": model,
                    **{k: v for k, v in ref.items() if k != "_net"},
                    "diff": np.nan, "diff_lo": np.nan, "diff_hi": np.nan})  # fmt: skip
        for sid in ("S-lag0", "S-lag2", "S-wed"):
            srs = _pick(rows, model, ablation=sid)
            if srs:
                row = {"sensitivity": f"{sid}: {DESCRIPTIONS[sid]}", "model": model,
                       **_summary(root, srs, rf, b0)}  # fmt: skip
                out.append(_diff(row, ref["_net"], rf, reps, seed))
    return pd.DataFrame(out)


def cost_borrow_table(log_path, root, rf, grid_bps=(0, 2, 5, 10, 25, 50)) -> pd.DataFrame:
    """T5 (costs / borrow): net Sharpe on the cost grid + break-even vs B0 for the headline
    strategies and the long-short A7; net Sharpe on the borrow grid for A7 (borrow is linear
    in the fee, so the path at fee b is the logged borrow path x b / logged fee)."""
    rows = _rows(log_path)
    b0 = _b0_path(root, rows, rf)
    sets = [(n, _pick([r for r in rows if r.get("ablation") is None], m, s))
            for n, m, s in HEADLINE]  # fmt: skip
    sets.append(("XGB long-short [A7]", [r for r in rows if r.get("ablation") == "A7"]))
    out = []
    for name, rs in sets:
        if not rs:
            continue
        d = _avg([daily(root, r, rf) for r in rs])
        rfe = rf.reindex(d.index)
        borrow = d["gross"] - d["net"] - d.get("cost", 0.0)
        traded = d["traded"] if "traded" in d else d["gross"] * 0.0
        row = {"strategy": name}
        for c in grid_bps:
            row[f"net_{c:g}bps"] = sharpe(d["gross"] - traded * c / 1e4 - borrow, rfe)
        path = {"gross": d["gross"], "traded": traded, "borrow": borrow}
        row["break_even_bps"] = (
            None
            if b0 is None or rs[0]["model"] == "equal_weight_bh"
            else break_even_vs(path, b0, rfe)
        )
        fee = float(rs[0].get("borrow_bps") or 0.0)
        cost10 = traded * 10 / 1e4
        long_short = rs[0].get("portfolio", {}).get("kind") == "long_short"
        for b in BORROW_GRID:
            scaled = borrow * (b / fee) if fee > 0 else borrow * 0.0
            row[f"net_borrow_{b}bps"] = (
                sharpe(d["gross"] - cost10 - scaled, rfe) if long_short
                else np.nan
            )  # fmt: skip
        out.append(row)
    return pd.DataFrame(out)


def attribution_table(series: dict, b0_name: str, factors: pd.DataFrame, rf: pd.Series):
    """T7: excess return (strategy - rf) and active return (strategy - B0) on the four French
    factors, Newey-West t-stats."""
    from edge_autopsy.attribution import factor_attribution

    out = []
    for name, s in series.items():
        rfe = rf.reindex(s.index)
        out.append({"strategy": name, "return": "excess", **factor_attribution(s - rfe, factors)})
        if name != b0_name:
            act = s - series[b0_name].reindex(s.index)
            out.append({"strategy": name, "return": "active vs B0",
                        **factor_attribution(act, factors)})  # fmt: skip
    return pd.DataFrame(out)
