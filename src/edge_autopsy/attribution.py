"""Factor attribution (P8 R3; ROADMAP: "Is it just momentum/beta?").

OLS of a strategy's daily excess return on the four French factors (Mkt-RF, SMB, HML,
UMD = `mom`) with Newey-West (HAC) standard errors, lag floor(4 (T/100)^(2/9)) (Newey-West
1994 plug-in; P8 ruling). Alpha is the intercept x 252 (annualised, arithmetic).
Factors are read only through `load_factors`, behind the same hold-out guard as the panel.
"""

from __future__ import annotations

import math
from pathlib import Path

import pandas as pd

from edge_autopsy.splits import holdout_guard

FACTORS = ["mkt_rf", "smb", "hml", "mom"]


def load_factors(path: Path, end, holdout_start) -> pd.DataFrame:
    end, holdout_start = pd.Timestamp(end), pd.Timestamp(holdout_start)
    if end >= holdout_start:
        holdout_guard()  # raises HoldoutSealedError unless unsealed (P9 only)
    f = pd.read_parquet(path, filters=[("date", "<=", end)])
    f = f[f.index <= end]  # belt and braces, as load_universe
    f.index = pd.DatetimeIndex(f.index).astype("datetime64[ns]")
    return f[[*FACTORS, "rf"]]


def nw_lags(T: int) -> int:
    return math.floor(4 * (T / 100) ** (2 / 9))


def factor_attribution(excess: pd.Series, factors: pd.DataFrame, lags: int | None = None) -> dict:
    import statsmodels.api as sm

    df = pd.concat({"y": excess}, axis=1).join(factors[FACTORS], how="inner").dropna()
    if len(df) < len(FACTORS) + 2:
        raise ValueError(f"strategy and factors overlap on only {len(df)} days")
    lags = nw_lags(len(df)) if lags is None else lags
    fit = sm.OLS(df["y"], sm.add_constant(df[FACTORS])).fit(
        cov_type="HAC", cov_kwds={"maxlags": lags}
    )
    out = {"alpha_ann": float(fit.params["const"] * 252), "alpha_t": float(fit.tvalues["const"])}
    for f in FACTORS:
        out[f"beta_{f}"] = float(fit.params[f])
        out[f"t_{f}"] = float(fit.tvalues[f])
    out |= {"r2": float(fit.rsquared), "n": int(len(df)), "nw_lags": int(lags)}
    return out
