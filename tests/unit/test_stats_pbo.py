"""S4: Probability of Backtest Overfitting by CSCV (Bailey, Borwein, Lopez de Prado & Zhu, S4)."""

import itertools
import math

import numpy as np
import pytest
from scipy.stats import rankdata

from edge_autopsy.stats.pbo import pbo_cscv


def reference_pbo(m, n_blocks):
    """Literal loop over the paper's algorithm, used to check the vectorised version."""
    blocks = np.array_split(np.arange(len(m)), n_blocks)
    logits = []
    for train in itertools.combinations(range(n_blocks), n_blocks // 2):
        tr = np.concatenate([blocks[b] for b in train])
        te = np.concatenate([blocks[b] for b in range(n_blocks) if b not in train])
        sr_tr = m[tr].mean(0) / m[tr].std(0, ddof=1)
        sr_te = m[te].mean(0) / m[te].std(0, ddof=1)
        best = int(np.argmax(sr_tr))
        w = rankdata(sr_te)[best] / (m.shape[1] + 1)
        logits.append(math.log(w / (1 - w)))
    logits = np.array(logits)
    return float(np.mean(logits < 0) + 0.5 * np.mean(logits == 0)), logits


def test_matches_the_literal_algorithm_on_random_data():
    rng = np.random.default_rng(0)
    m = rng.normal(0, 1, (403, 7))  # 403 rows: blocks of unequal size (array_split)
    m[:, 2] += 0.05
    out = pbo_cscv(m, n_blocks=8)
    ref_pbo, ref_logits = reference_pbo(m, 8)
    assert out["n_splits"] == math.comb(8, 4) == 70
    assert out["share_tied"] > 0  # odd N: the median OOS rank occurs, so the tie rule is exercised
    assert out["pbo"] == pytest.approx(ref_pbo)
    assert out["pbo_paper"] == pytest.approx(np.mean(ref_logits <= 0))
    np.testing.assert_allclose(out["logits"], ref_logits, rtol=1e-10, atol=1e-12)


def test_default_uses_16_blocks_and_all_12870_splits():
    m = np.random.default_rng(1).normal(size=(1600, 5))
    out = pbo_cscv(m)
    assert out["n_blocks"] == 16 and out["n_splits"] == 12_870 == len(out["logits"])


def test_noise_trials_give_pbo_near_one_half():
    """S4 acceptance (noise). One CSCV draw is noisy (sd ~0.2 across datasets), so average
    over 40 seeds (se ~0.03). N = 9 is odd like the dev matrix: with the paper-literal rule
    (logit <= 0) the null mean would be 5/9 = 0.556; ties counted half give 0.5."""
    vals = [pbo_cscv(np.random.default_rng(s).normal(0, 0.01, (1600, 9)))["pbo"] for s in range(40)]
    print("noise PBO mean over 40 seeds", round(float(np.mean(vals)), 3))
    assert np.mean(vals) == pytest.approx(0.5, abs=0.07)


def test_one_dominant_config_gives_pbo_near_zero():
    """S4 acceptance (dominant config)."""
    rng = np.random.default_rng(2)
    m = rng.normal(0, 0.01, (3200, 20))
    m[:, 7] += 0.002  # daily Sharpe 0.2 vs 0 for the rest
    out = pbo_cscv(m)
    assert out["pbo"] < 0.02


def test_overfit_selection_gives_pbo_near_one():
    """Configs win on alternating blocks (even configs on even blocks, odd on odd): the
    in-sample winner is whichever parity the training half over-weights, so out of sample it
    holds the bad blocks. Expected PBO: 1 on the 62 % of splits with an unequal parity mix,
    ~0.5 on the 38 % (C(8,4)^2 / C(16,8)) with 4/4 -> about 0.81."""
    rng = np.random.default_rng(3)
    t, n = 3200, 10
    m = rng.normal(0, 0.01, (t, n))
    blocks = np.array_split(np.arange(t), 16)
    for j in range(n):
        for b in range(16):
            m[blocks[b], j] += 0.003 if (b + j) % 2 == 0 else -0.003
    out = pbo_cscv(m)
    print("overfit PBO", out["pbo"])
    assert out["pbo"] > 0.7


def test_validation():
    m = np.random.default_rng(4).normal(size=(160, 4))
    with pytest.raises(ValueError):
        pbo_cscv(m, n_blocks=15)  # odd
    with pytest.raises(ValueError):
        pbo_cscv(m[:, :1])  # one trial
    bad = m.copy()
    bad[3, 1] = np.nan
    with pytest.raises(ValueError):
        pbo_cscv(bad)
    with pytest.raises(ValueError):
        pbo_cscv(m[:20], n_blocks=16)  # blocks of one row have no std
