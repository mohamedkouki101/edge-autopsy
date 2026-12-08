"""Regime analysis (P8 R1; PLAN §8.3). Descriptive only: no regime-conditional strategy is
built from it (that would be a new, unregistered trial).

States at close t, from market data <= t (K12):
- vol: market 63-day realised vol, terciles with thresholds from the *expanding*
  distribution of that vol on days < t (no state before 252 past values);
- market: bull if the trailing 252-day compounded market return is > 0, else bear.
A day's return is classified by the state at the previous close (`day_labels`), a weekly IC
at rebalance date t by the state at t (its label starts after t). Calendar groupings: NBER
recessions (ex-post, descriptive; month after the peak .. trough month), decades and named
dev windows. The hold-out windows (2020 crash, 2022) wait for P9 (P8 ruling, R1 scope).
Callers pass the market from the sample floor (1963-07-01), as for the market z-scores.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from edge_autopsy.metrics import hit_rate_vs, sharpe
from edge_autopsy.stats.bootstrap import DEFAULT_REPS, sharpe_ci

VOL_WINDOW = 63
TREND_WINDOW = 252
MIN_HISTORY = 252  # past vol values before tercile thresholds exist

# NBER US business cycle (peak month, trough month); recession = month after peak .. trough.
# Source: NBER Business Cycle Dating Committee table (nber.org, "US Business Cycle Expansions
# and Contractions"). Typed in from the published table; ex-post dating, descriptive only.
NBER_RECESSIONS = [
    ("1969-12", "1970-11"), ("1973-11", "1975-03"), ("1980-01", "1980-07"),
    ("1981-07", "1982-11"), ("1990-07", "1991-03"), ("2001-03", "2001-11"),
    ("2007-12", "2009-06"), ("2020-02", "2020-04"),
]  # fmt: skip

NAMED_WINDOWS = {  # PLAN §8.3, dev part
    "1987 crash (Oct 1987)": ("1987-10-01", "1987-10-31"),
    "Dot-com bust (2000-03 to 2002-10)": ("2000-03-01", "2002-10-31"),
    "GFC (2007-10 to 2009-03)": ("2007-10-01", "2009-03-31"),
}
HOLDOUT_WINDOWS = {  # PLAN §8.3, inside the hold-out: P9 only
    "COVID crash (2020-02 to 2020-04)": ("2020-02-01", "2020-04-30"),
    "2022": ("2022-01-01", "2022-12-31"),
}
ORDER = {
    "vol": ["low", "mid", "high"],
    "market": ["bull", "bear"],
    "nber": ["expansion", "recession"],
}
KINDS = ("vol", "market", "nber", "decade", "named")


def vol_state(mkt: pd.Series) -> pd.Series:
    v = mkt.rolling(VOL_WINDOW, min_periods=VOL_WINDOW).std()
    past = v.shift(1).expanding(min_periods=MIN_HISTORY)
    lo, hi = past.quantile(1 / 3), past.quantile(2 / 3)
    out = pd.Series(np.where(v <= lo, "low", np.where(v > hi, "high", "mid")), index=mkt.index)
    return out.where(lo.notna() & v.notna()).rename("vol")


def trend_state(mkt: pd.Series) -> pd.Series:
    trail = np.expm1(np.log1p(mkt).rolling(TREND_WINDOW, min_periods=TREND_WINDOW).sum())
    out = pd.Series(np.where(trail > 0, "bull", "bear"), index=mkt.index)
    return out.where(trail.notna()).rename("market")


def nber_state(index) -> pd.Series:
    idx = pd.DatetimeIndex(index)
    rec = np.zeros(len(idx), dtype=bool)
    for peak, trough in NBER_RECESSIONS:
        lo = (pd.Period(peak, "M") + 1).start_time
        hi = pd.Period(trough, "M").end_time
        rec |= (idx >= lo) & (idx <= hi)
    return pd.Series(np.where(rec, "recession", "expansion"), index=idx, name="nber")


def _calendar(idx: pd.DatetimeIndex) -> pd.DataFrame:
    named = pd.Series(np.nan, index=idx, dtype=object)
    for name, (lo, hi) in NAMED_WINDOWS.items():
        named[(idx >= pd.Timestamp(lo)) & (idx <= pd.Timestamp(hi))] = name
    return pd.DataFrame(
        {
            "nber": nber_state(idx).to_numpy(),
            "decade": [f"{y // 10 * 10}s" for y in idx.year],
            "named": named.to_numpy(),
        },
        index=idx,
    )


def states(mkt: pd.Series) -> pd.DataFrame:
    """vol / market states at close t (data <= t)."""
    return pd.concat([vol_state(mkt), trend_state(mkt)], axis=1)


def day_labels(mkt: pd.Series) -> pd.DataFrame:
    """Regime of each day's return: vol / market from the previous close, plus calendar."""
    st = states(mkt).shift(1)
    return pd.concat([st, _calendar(st.index)], axis=1)


def week_labels(mkt: pd.Series, dates) -> pd.DataFrame:
    """Regime of a weekly IC at rebalance date t: the state at t, plus calendar."""
    dates = pd.DatetimeIndex(dates)
    return pd.concat([states(mkt).reindex(dates), _calendar(dates)], axis=1)


def _regimes(kind: str, values: pd.Series) -> list[str]:
    seen = [v for v in values.dropna().unique()]
    if kind in ORDER:
        return [v for v in ORDER[kind] if v in seen]
    if kind == "named":
        return [v for v in NAMED_WINDOWS if v in seen]
    return sorted(seen)


def regime_table(
    series: dict[str, pd.Series],
    b0: pd.Series,
    rf: pd.Series,
    ics: dict[str, pd.Series | None],
    mkt: pd.Series,
    reps: int = DEFAULT_REPS,
    seed: int = 0,
) -> pd.DataFrame:
    """Per strategy and regime: days, annualised net Sharpe with stationary-bootstrap CI
    (on the regime's days, concatenated), active return vs B0 (annualised mean), weekly hit
    rate vs B0, mean weekly IC and its number of weeks."""
    out = []
    for name, s in series.items():
        days = day_labels(mkt).reindex(s.index)
        ic = ics.get(name)
        ic = None if ic is None else ic.loc[s.index[0] : s.index[-1]]
        weeks = None if ic is None else week_labels(mkt, ic.index)
        groups = [("all", "all", pd.Series(True, index=s.index), None)]
        for kind in KINDS:
            for reg in _regimes(kind, days[kind]):
                wk = None if weeks is None else (weeks[kind] == reg).to_numpy()
                groups.append((kind, reg, days[kind] == reg, wk))
        for kind, reg, m, wk in groups:
            m = m.to_numpy()
            if m.sum() < 2:
                continue
            x, b, r = s[m], b0.reindex(s.index)[m], rf.reindex(s.index)[m]
            ci = sharpe_ci(x, r, reps=reps, seed=seed)
            if ic is None:
                ic_mean, n_weeks = np.nan, 0
            else:
                sel = ic if wk is None else ic[wk]
                ic_mean, n_weeks = float(sel.mean()), int(sel.notna().sum())
            out.append(
                {
                    "strategy": name,
                    "kind": kind,
                    "regime": reg,
                    "n_days": int(m.sum()),
                    "sharpe": sharpe(x, r),
                    "ci_lo": ci["lo"],
                    "ci_hi": ci["hi"],
                    "active_ann": float((x - b).mean() * 252),
                    "hit_rate": hit_rate_vs(x, b),
                    "ic_mean": ic_mean,
                    "n_weeks": n_weeks,
                }  # fmt: skip
            )
    return pd.DataFrame(out)
