"""S5: Hansen SPA and Romano-Wolf StepM vs the B0 benchmark (arch, N20). Losses = -returns."""

import numpy as np
import pandas as pd
import pytest

from edge_autopsy.stats.spa import spa_test

T = 4000


def world(seed, edges):
    """Benchmark + models sharing a common market term; `edges` = daily mean edge per model."""
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2000-01-03", periods=T)
    common = rng.normal(0.0003, 0.01, T)
    bench = pd.Series(common + rng.normal(0, 0.004, T), idx, name="B0")
    models = pd.DataFrame(
        {f"m{i}": common + e + rng.normal(0, 0.004, T) for i, e in enumerate(edges)}, index=idx
    )
    return bench, models


def test_planted_edge_is_detected_and_stepm_names_only_that_model():
    """S5 acceptance (rejects with a planted edge). 4 bp/day on 4000 days, idiosyncratic sd
    ~57 bp of the difference: t ~ 4.4."""
    bench, models = world(0, [0.0, 0.0, 0.0004, 0.0, 0.0])
    out = spa_test(bench, models, reps=1000, seed=1)
    assert out["pvalue"] < 0.01
    assert out["superior_models"] == ["m2"]
    assert set(out["pvalues"]) == {"lower", "consistent", "upper"}
    assert out["pvalue"] == out["pvalues"]["consistent"]


@pytest.mark.slow
def test_size_on_noise_is_close_to_nominal():
    """S5 acceptance (does not reject on noise), as a size test: across 200 null worlds the 5 %
    test rejects about 5 % of the time. A 20-world version failed at 5/20 on seeds 100-119;
    100 worlds gave 7 % (block = 1 the same), so it was the draw, not the wrapper (P5 ledger).
    Binomial(200, 0.05) sd = 1.5 %; the band [1 %, 10 %] is about 3 sd either side."""
    rejections, misnamed = 0, 0
    for s in range(200):
        bench, models = world(5000 + s, [0.0] * 5)
        out = spa_test(bench, models, reps=500, seed=s)
        rejections += out["pvalue"] < 0.05
        misnamed += bool(out["superior_models"])
    print(f"null: SPA rejects {rejections}/200, StepM names a model in {misnamed}/200")
    assert 0.01 <= rejections / 200 <= 0.10
    assert misnamed / 200 <= 0.10  # StepM controls the family-wise error at 5 %


def test_a_worse_model_is_not_called_superior():
    """Sign check: losses are -returns, so a model 4 bp/day *below* B0 must not reject."""
    bench, models = world(2, [-0.0004, 0.0, 0.0])
    out = spa_test(bench, models, reps=1000, seed=1)
    assert out["pvalue"] > 0.2
    assert out["superior_models"] == []


def test_reproducible_headline_is_consistent_and_block_length_from_all_series():
    # a mildly negative and a clearly bad model make lower < consistent < upper
    bench, models = world(3, [0.0001, -0.0001, -0.001])
    # one persistent model (AR(1) phi 0.8) so the max-over-series block rule matters
    rng = np.random.default_rng(30)
    ar = np.zeros(T)
    for t in range(1, T):
        ar[t] = 0.8 * ar[t - 1] + rng.normal(0, 0.003)
    models["m_ar"] = bench.to_numpy() + ar
    a = spa_test(bench, models, reps=300, seed=5)
    b = spa_test(bench, models, reps=300, seed=5)
    assert a["pvalues"] == b["pvalues"] and a["superior_models"] == b["superior_models"]
    assert a["reps"] == 300
    from edge_autopsy.stats.bootstrap import block_length

    assert a["block"] == block_length(bench.to_numpy(), models.to_numpy())
    assert a["block"] > block_length(bench.to_numpy())
    p = a["pvalues"]
    assert p["lower"] < p["consistent"] < p["upper"]  # they differ here, unlike the edge world
    assert a["pvalue"] == p["consistent"]


def test_validation():
    bench, models = world(4, [0.0, 0.0])
    with pytest.raises(ValueError):
        spa_test(bench.iloc[1:], models, reps=10)
    shifted = pd.Series(bench.to_numpy(), index=bench.index + pd.offsets.BDay(1))
    with pytest.raises(ValueError):
        spa_test(shifted, models, reps=10)  # same length, misaligned dates
    bad = models.copy()
    bad.iloc[5, 0] = np.nan
    with pytest.raises(ValueError):
        spa_test(bench, bad, reps=10)
