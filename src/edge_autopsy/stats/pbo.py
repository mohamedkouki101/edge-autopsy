"""Probability of Backtest Overfitting by combinatorially symmetric cross-validation (task S4;
Bailey, Borwein, Lopez de Prado & Zhu 2017, S4; PLAN §2.1).

Input: a T x N matrix of daily returns, one column per trial (config). Rows are cut into S
contiguous blocks (`np.array_split`, so sizes differ by at most one row). For each of the
C(S, S/2) ways to pick S/2 blocks as in-sample (IS), the rest is out-of-sample (OOS):

    n*    = argmax_n Sharpe_IS(n)
    w     = rank of n* among the OOS Sharpes (1 = worst) / (N + 1)
    logit = ln(w / (1 - w))

PBO = share of splits with logit < 0, i.e. the IS winner lands in the bottom half OOS, with
logit == 0 (odd N, winner exactly at the OOS median) counted as one half. The paper integrates
the logit density over (-inf, 0], and a literal `logit <= 0` puts the null at (N+1)/(2N), which
is 0.556 for the 9 dev trials. Ties counted half make the null exactly 0.5 for any N (P5 ledger
ruling); `pbo_paper` reports the literal version too. Noise gives about 0.5; a genuinely
dominant config gives about 0.

Vectorised: per-block sums and sums of squares, combined by a (splits x blocks) mask matmul.
Columns are demeaned first so the variance step does not lose precision.
"""

from __future__ import annotations

import itertools

import numpy as np
from scipy.stats import rankdata

DEFAULT_BLOCKS = 16


def _split_sharpes(mask, n_b, s_b, q_b, centre):
    n = mask @ n_b
    s = mask @ s_b
    q = mask @ q_b
    var = (q - s**2 / n[:, None]) / (n[:, None] - 1)
    return (s / n[:, None] + centre) / np.sqrt(var)


def pbo_cscv(perf: np.ndarray, n_blocks: int = DEFAULT_BLOCKS) -> dict:
    m = np.asarray(perf, dtype=float)
    if m.ndim != 2 or m.shape[1] < 2:
        raise ValueError("need a T x N matrix with at least 2 trials (columns)")
    if n_blocks % 2 or n_blocks < 2:
        raise ValueError(f"n_blocks must be even and >= 2, got {n_blocks}")
    if np.isnan(m).any():
        raise ValueError("NaN in the trial return matrix; align trials on common dates first")
    if len(m) < 2 * n_blocks:
        raise ValueError(f"{len(m)} rows is too few for {n_blocks} blocks of at least 2 rows")

    centre = m.mean(0)
    y = m - centre
    blocks = np.array_split(np.arange(len(m)), n_blocks)
    n_b = np.array([len(b) for b in blocks], dtype=float)
    s_b = np.stack([y[b].sum(0) for b in blocks])
    q_b = np.stack([(y[b] ** 2).sum(0) for b in blocks])

    combos = list(itertools.combinations(range(n_blocks), n_blocks // 2))
    is_mask = np.zeros((len(combos), n_blocks))
    for i, c in enumerate(combos):
        is_mask[i, list(c)] = 1.0
    sr_is = _split_sharpes(is_mask, n_b, s_b, q_b, centre)
    sr_oos = _split_sharpes(1.0 - is_mask, n_b, s_b, q_b, centre)
    if not (np.isfinite(sr_is).all() and np.isfinite(sr_oos).all()):
        raise ValueError("a trial has zero variance on some split; Sharpe undefined")

    best = np.argmax(sr_is, axis=1)
    ranks = rankdata(sr_oos, axis=1)[np.arange(len(combos)), best]
    w = ranks / (m.shape[1] + 1)
    logits = np.log(w / (1 - w))
    return {
        "pbo": float(np.mean(logits < 0) + 0.5 * np.mean(logits == 0)),
        "pbo_paper": float(np.mean(logits <= 0)),
        "share_tied": float(np.mean(logits == 0)),
        "logits": logits,
        "n_splits": len(combos),
        "n_blocks": n_blocks,
        "n_trials": m.shape[1],
    }
