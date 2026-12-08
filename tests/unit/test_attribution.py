"""P8 R3: factor attribution (ROADMAP R3: OLS on Mkt, SMB, HML, UMD with Newey-West).

"Is it just momentum / beta?" A strategy's daily excess return regressed on the four French
factors; alpha annualised (x 252) with its HAC t-stat. Factors are read behind the hold-out
guard, like the panel."""

import math

import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm

from edge_autopsy.attribution import FACTORS, factor_attribution, load_factors, nw_lags
from edge_autopsy.splits import HoldoutSealedError

IDX = pd.bdate_range("2000-01-03", periods=3000, name="date")


def _factors(seed=0):
    rng = np.random.default_rng(seed)
    return pd.DataFrame(rng.normal(0.0003, 0.01, (len(IDX), 4)), index=IDX, columns=FACTORS)


def test_recovers_planted_alpha_and_loadings_and_equals_statsmodels_hac():
    f = _factors()
    rng = np.random.default_rng(1)
    y = 0.0004 + 1.0 * f["mkt_rf"] + 0.5 * f["mom"] + rng.normal(0, 0.002, len(IDX))
    out = factor_attribution(y, f)
    assert out["beta_mkt_rf"] == pytest.approx(1.0, abs=0.02)
    assert out["beta_mom"] == pytest.approx(0.5, abs=0.02)
    assert out["beta_smb"] == pytest.approx(0.0, abs=0.02)
    assert out["alpha_ann"] == pytest.approx(0.0004 * 252, abs=0.02)
    lags = nw_lags(len(IDX))
    ref = sm.OLS(y, sm.add_constant(f)).fit(cov_type="HAC", cov_kwds={"maxlags": lags})
    assert out["alpha_t"] == pytest.approx(ref.tvalues["const"], rel=1e-10)
    assert out["t_mom"] == pytest.approx(ref.tvalues["mom"], rel=1e-10)
    assert out["r2"] == pytest.approx(ref.rsquared, rel=1e-12)
    assert out["n"] == len(IDX) and out["nw_lags"] == lags


def test_nw_lag_rule_and_alignment():
    assert nw_lags(9333) == math.floor(4 * (9333 / 100) ** (2 / 9)) == 10
    f = _factors(2)
    y = f["mkt_rf"].iloc[100:] * 1.2
    out = factor_attribution(y, f)  # inner join on dates
    assert out["n"] == len(IDX) - 100 and out["beta_mkt_rf"] == pytest.approx(1.2)
    with pytest.raises(ValueError, match="overlap"):
        factor_attribution(pd.Series(0.0, index=IDX + pd.Timedelta(days=20000)), f)


def test_factor_loader_is_behind_the_holdout_guard(tmp_path, monkeypatch):
    days = pd.bdate_range("2016-12-20", "2017-01-10", name="date")
    df = pd.DataFrame(0.001, index=days, columns=[*FACTORS, "rf", "mkt"])
    p = tmp_path / "ff_factors_daily.parquet"
    df.to_parquet(p)
    monkeypatch.delenv("UNSEAL", raising=False)
    f = load_factors(p, end="2016-12-31", holdout_start="2017-01-02")
    assert f.index.max() <= pd.Timestamp("2016-12-31") and list(f.columns) == [*FACTORS, "rf"]
    with pytest.raises(HoldoutSealedError):
        load_factors(p, end="2017-01-05", holdout_start="2017-01-02")
