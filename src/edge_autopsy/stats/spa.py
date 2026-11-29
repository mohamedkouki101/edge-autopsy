"""Superior Predictive Ability vs the B0 benchmark (task S5; PLAN §2.1, N20).

Wraps `arch.bootstrap.SPA` (Hansen 2005; reports lower / consistent / upper p-values, the
consistent one is the headline) and `StepM` (Romano & Wolf 2005, family-wise error control,
names the models that beat the benchmark). Losses are negative daily returns (ROADMAP S5), so
the null is "no model has a higher mean daily return than B0". This tests *mean* returns, not
Sharpe ratios. rf cancels in the loss differential and is not needed.

Block length follows the P5 ledger ruling: ceil(Politis-White stationary), the max over the
benchmark and every model.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from arch.bootstrap import SPA, StepM

from edge_autopsy.stats.bootstrap import DEFAULT_REPS, block_length


def spa_test(
    benchmark: pd.Series,
    models: pd.DataFrame,
    reps: int = DEFAULT_REPS,
    seed: int = 0,
    size: float = 0.05,
) -> dict:
    if not benchmark.index.equals(models.index):
        raise ValueError("benchmark and models need identical date indices")
    if benchmark.isna().any() or models.isna().any().any():
        raise ValueError("NaN in returns; align on common dates first")
    b_loss = -benchmark.to_numpy(dtype=float)
    m_loss = -models.to_numpy(dtype=float)
    block = block_length(benchmark.to_numpy(dtype=float), models.to_numpy(dtype=float))

    spa = SPA(b_loss, m_loss, block_size=block, reps=reps, seed=seed)
    spa.compute()
    pvals = {k: float(v) for k, v in spa.pvalues.items()}

    stepm = StepM(b_loss, m_loss, size=size, block_size=block, reps=reps, seed=seed)
    stepm.compute()
    names = list(models.columns)
    superior = sorted(names[int(i)] for i in np.atleast_1d(stepm.superior_models))
    return {
        "pvalue": pvals["consistent"],
        "pvalues": pvals,
        "superior_models": superior,
        "size": size,
        "block": block,
        "reps": reps,
        "seed": seed,
    }
