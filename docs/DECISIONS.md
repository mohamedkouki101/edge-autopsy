# Decisions log

Dated record of every "why X not Y". The canonical, running log lives in `CLAUDE.md` (Decisions log); entries that matter for interviews are copied here at phase exits.

## P0–P1 (2026-11-07)

- **Sample start 1963-07-05, not 1927.** PLAN §5.5's rule (first week with ≥ 30 industries)
  gave 1927-05-06. The 1930s portfolios are thin: all 19 daily moves of 50 % or more are in
  1930–35, and the 1987 crash ranks 139th by |return|. With a 1963-07-01 floor the crash ranks
  4th/5th and there are still 16.5 years of training before the first 1980 test year.
  Rejected: 1927 (noisy), 1970-07 all-49 (breaks the 10-year minimum training window).
- **ETF total return from close + dividends, not Yahoo's Adj Close.** Adj Close implies
  Close/(prev − div) − 1 on ex-dates, up to 1.3e-4 away from the CRSP convention French uses.
- **CPU-only torch; uv lock; tasks.py runner** (Windows has no make).
- **Strict configs** (`extra="forbid"`) and a key-order-independent `config_hash`.
- **Data revisions can't move the sample silently** (sha256 manifest, archived old files, diff report, sample_start guard).

## P2 (2026-11-08)

- **Own engine, every timing rule tested and mutation-tested.** A planted same-bar leak, turnover
  measured against targets instead of drifted weights, borrow charged on the fill day, cost
  charged a day late and a disabled band rule: each is caught by a specific test.
- **Metrics match QuantStats exactly** (Sharpe, Sortino, vol, MDD; diff 0.0) and the textbook formulas.
- **The hold-out is unreachable from P2 code**: the loader raises for any date ≥ 2017-01-02.
- **First numbers (dev 1980–2016, 10 bps):** see CLAUDE.md §5. Industry momentum beats equal-weight
  buy-and-hold gross (0.650 vs 0.520) and keeps a smaller lead net (0.582 vs 0.518); 1-week reversal
  dies on costs (0.554 → 0.149).
- **Label = holding period (decision 2026-11-08, Kouki).** PLAN §3.2 says the label is "the 5-day
  return starting at the fill, so the model learns exactly what the strategy earns". Those two
  halves disagree in the 17.2 % of weeks with fewer than 5 trading days (holidays). We kept the
  second half: the label at rebalance t is the compounded return from the fill at close t+1 to
  the next fill. `horizon = 5` is now the maximum hold (the code raises if exceeded), so the
  6-day purge (PLAN §5.5) is unchanged. A test checks label = backtest earnings; on real dev data
  the max difference is 0.0. The fixed 5-day label stays available (`label: fixed_horizon`)
  for daily-sampled diagnostics such as leak lab L5. Baseline IC changes slightly
  (momentum 0.0378 → 0.0361, t 5.55 → 5.38); portfolio metrics are unchanged.

## P3 (2026-11-08)

- **Git-free provenance (Kouki: no git in AI sessions).** Runs carry `code_hash` (sha256 of src/,
  configs/, pyproject.toml, uv.lock, tasks.py; CRLF→LF) instead of git commit/dirty. The
  pre-registration is frozen by a sha256 in `PREREGISTRATION.lock`, not a `prereg-v1` tag; the
  public timestamp is Kouki's push of that file.
- **V2 purge rule, exactly.** A sample dated t has label end = the trading day `purge_days`
  (= lag + horizon = 6) after t. A training sample before a test block is kept only if its
  label end is strictly before the first test date (K3); a label end past the available data
  counts as overlapping. Training samples after a block (inner folds, CPCV) are purged up to the
  last test label end and embargoed for `embargo_weeks` × 5 more trading days. The config
  refuses `purge_days < lag + horizon`.
- **Refit blocks count rebalances (52), as PLAN §5.5 says**, rather than calendar years. They
  drift about a week per year, giving 38 dev folds, the last one 7 weeks long. Every dev week is
  tested exactly once either way.
- **V3 hold-out guard, git-free.** `holdout_guard()` opens the hold-out only if UNSEAL is exactly
  `I_ACCEPT` and `PREREGISTRATION.md` still matches its lock (instead of "the `prereg-v1` tag
  exists"). This is stricter than the tag check: a tag can exist while the file has been edited
  since. The loader, the hold-out walk-forward and hold-out log rows all go through it.
- **V4 inner folds are forward-only.** PLAN §5.5 says "the last 3 years are split into 3 one-year
  inner validation folds (each purged)" without saying whether training may include dates after
  a validation year. We train each inner fold only on dates before it (like the outer
  walk-forward), so the model never learns from the future relative to what it is scored on.
  Ties in mean inner IC go to the first config in the declared grid; a config with an undefined
  IC (constant predictions) can never be chosen.
- **V5 one pipeline for every model.** `run_experiment` takes a rule model (scores from data
  <= t) or a learned model (walk-forward + nested tuning + refit) and runs both through the same
  portfolio, backtest, metrics and log code as the B5 baselines. Check: B2-B4 rerun through it
  reproduce their logged rows exactly. Learned models train on the demeaned label
  (PREREGISTRATION §3) of available assets only, and hold positions only on test dates.
- **Trial accounting logged both ways.** Each row has `n_inner_trials` (configs compared) and
  `n_inner_fits` (folds x configs x inner folds). Which one enters the Deflated Sharpe N is
  decided in P8 and disclosed; logging both means no rerun is needed.

## P4 (2026-11-08)

- **Feature count: 11 per-asset features, 14 in total (PREREGISTRATION Amendment 1).** PLAN §5.4
  and the frozen pre-registration list 11 per-asset features but call them "10" (and the input
  a "13-feature vector"). Kouki chose to keep the list as written. Alternatives were to drop
  `ret_252` (Spearman 0.955 with `mom_12_1` on dev data) or `ret_5` (close to baseline B4).
  The amendment was appended, not edited in, before any feature matrix was built.
- **Market z-scores start at the 1963-07-01 sample floor** with 252 past days required
  (Kouki), consistent with excluding the thin 1926–63 portfolios (D3). The alternative,
  starting in 1926, would let 1930s thin-portfolio dispersion set the scale.
- **Exact feature formulas are pre-registered** (Amendment 1 table): daily volatility (not
  annualised; ranks are scale-free), beta on raw daily returns against (Mkt-RF)+RF, and drawdown
  measured from the window start.
- **XGBoost final refit tree count = mean early-stopping round of the inner folds.** The plan
  asks for early stopping on the inner validation fold and then a refit on the whole training
  window, which has no validation data. The refit uses the selected config's mean best
  iteration (+1) over its 3 inner folds; it is logged per fold in `trials.json`.
- **Synthetic planted leak = the first earned day's return (`shift(-2)` with lag 1).** PLAN
  §8.2's L2 (`shift(-1)`) is the close t → t+1 return, which a lag-1 strategy never earns; on
  noise data it gives IC −0.001 (no inflation), while `shift(-2)` gives IC 0.43. Both are caught
  by the K2 check. The L2 definition for the leak lab is to be confirmed with Kouki in P6.
- **P4 dev runs are the 4 pre-registered trials, run once** (ridge and XGB, expanding and
  rolling; `tasks.py dev-models`). Determinism was checked on real data without logging extra
  trials (fold-1 XGB fit twice, bit-identical). The dev table is generated from the log, and
  each row is checked against its logged net Sharpe before it is printed.

## P5 (2026-11-09)

- **Every PSR / DSR input is a per-period (daily) Sharpe with Pearson kurtosis**, as in Bailey &
  López de Prado. The DSR code reproduces their worked example (SR0 0.1132, DSR 0.9004).
  Annualised (√252) Sharpe, and the bootstrap CIs on it, are for display only.
- **DSR takes N separately from the trial Sharpes.** V[SR] uses ddof 1 and comes from the dev
  rows, the only trials with a return series. N is reported both ways (distinct dev configs +
  inner configs = 43; + inner fits = 3,885). Kouki chooses at P8. The reading matters: on dev,
  momentum's DSR is 0.966 with N = 43 and 0.781 with N = 3,885.
- **Bootstrap block length = ceil(Politis–White stationary), minimum 1, max over paired series.**
  CIs are percentile CIs from 10,000 stationary-bootstrap reps. AR(1) coverage is 0.953 over
  300 simulations.
- **PBO counts a logit of exactly 0 as one half.** With an odd number of trials (9 dev rows),
  the in-sample winner can land exactly on the out-of-sample median. The paper-literal `≤ 0`
  then puts the null at (N+1)/2N = 0.556; this was confirmed by simulation (0.553 ± 0.014 at
  N = 9). Counting ties as half restores 0.5. The literal value is reported next to it, and
  blocks are `np.array_split` (sizes differ by ≤ 1 row) so that no data is dropped.
- **SPA compares mean net daily returns against B0** (losses = −returns, per the roadmap), not
  Sharpe ratios. The consistent p-value is the headline. Null size is 3.5 % over 200 simulated
  worlds.
- **PLAN §9.2 "noise: DSR < 0.5" is tested as a distribution, not one draw.** The best of N
  noise trials sits near E[max] by construction. Over 500 null worlds, DSR < 0.5 in 55 % and
  DSR ≥ 0.95 in 0 % (undeflated PSR ≥ 0.95 in 63 %). End to end on the noise world (22
  single-feature rules, active gross returns): PSR 0.931 → DSR 0.490, PBO 0.747. Active
  returns are used because the seed-12 market drew Sharpe −0.37 over the test window, which
  made the absolute version pass trivially.
- **Reading of dev PBO 0.169.** A low PBO means the in-sample ranking persists. It does not mean
  an edge exists. The 9 dev rows are long-only and 0.91 correlated; momentum wins in-sample in
  59 % of splits. SPA (p 0.153) and the paired Sharpe-difference CIs vs B0 (all include 0
  except reversal, which is significantly worse) show no evidence that any model beats
  buy-and-hold on dev. Pure noise passes H4 ("PBO < 0.5") about half the time, so H4 is weak
  evidence on its own.

## P6 (2026-11-09 → 2026-11-22)

- **Every leak runs through the honest runner with one switch** (`run_experiment(phase="leaklab",
  leak=...)`). The runner refuses a leak in any other phase and the leaklab phase without a
  leak, so a leak can never become a dev or hold-out row. Leak rows don't count as DSR trials.
- **PLAN L6 ("run 24 configs on the hold-out, report the max") was not run as written.** It
  contradicts the sealed hold-out (Rule 4), and unsealing can't be undone. Kouki chose
  (2026-11-10) to run the same selection on a dev pseudo-hold-out (2012–2016): the 12
  pre-registered XGB configs × {expanding, rolling}, reporting the best net Sharpe on the same
  window. The real hold-out is untouched.
- **L1 = lag 0 and positions re-dated one day back**, so the signal day's own return is earned.
  Lag 0 alone is not a look-ahead in this engine (fill at close t, earn t+1). The model is
  unchanged, so L1 replays the honest scores. The replay was checked to reproduce the honest
  daily file exactly.
- **L2 was run as PLAN wrote it (`shift(-1)`), plus L2b (`shift(-2)`, the first earned day) at
  Kouki's request.** Expected: L2 harmless under lag 1, as on i.i.d. synthetic data. Found: L2
  inflates net Sharpe ×1.23 on real data, because industry returns are serially correlated, so
  the fill day's return predicts the earned days. The one-day lag protects only when returns
  have no autocorrelation.
- **L3 replaces the causal features with full-sample per-asset time-series z-scores.** The
  inflation therefore mixes the leak with a change of representation (ranks → z); a non-leaky
  TS-z control was not run.
- **L4 validates and early-stops on the outer test block.** **L5 trains on every day with fixed
  5-day labels, purge 0, embargo 0**; trading and evaluation are unchanged, so the leak is the
  only difference. In expanding walk-forward the overlap touches only each fold's last week,
  so L5's small inflation (net ×1.08) is the expected size, not a failed injection.
- **Each leak has a test that catches it** (`tests/unit/test_leaks_caught.py`): the same check
  passes on the honest component and fails with the leak (strict xfail, so a check that stops
  catching its leak turns the suite red). K1 catches L1, K2 catches L2/L2b/L3, K5 catches L4,
  K3 catches L5, and a selection check catches L6 (the reported choice moves when the
  evaluation window's returns are redrawn).
- **L6's comparator is the honest run sliced to 2012–2016**, with its IC recomputed from saved
  scores. The recomputation is checked against the logged full-window IC first. Honest IC on
  that window is only 0.004, below all 12 fixed expanding configs. This was checked: per fold,
  honest predictions rank-correlate 0.95–0.99 with the L6 run of the config it picked. The low
  value comes from its 2015–16 pick (IC −0.06 that year, the same in the L6 run).
- **Results (dev, net 10 bps; honest XGB-exp 0.445):** L1 0.668 (×1.50), L2 0.548 (×1.23),
  L2b 3.323 (×7.47, IC 0.43), L3 0.520 (×1.17), L4 0.682 (×1.53), L5 0.480 (×1.08). L6 on
  2012–2016: best of 24 is 0.960 vs honest 0.628 (×1.53) and a median trial of 0.596. Its PSR
  is 0.983, but its DSR with its own 24 trials is 0.899, below the 0.95 bar: deflation catches
  the best-of-N pick.

## P7 (2026-11-29 → 2026-11-30)

- **The LSTM sees no new information.** Its input at (t, asset) is the same 14 features at the
  last L rebalance dates, oldest first, so the last step is exactly the tabular row (tested
  exact on all 231,378 dev rows). One 168-column table built at L = 12 serves L = 4 as its
  tail, and the same builder flattened at L = 4 feeds XGBoost in the A9 ablation.
- **Settings the pre-registration left open were fixed before any real fit and never tuned:**
  dropout on the last hidden state (torch's LSTM dropout is a no-op with one layer), batch
  512, at most 200 epochs, early stop on validation MSE with patience 10 and the best epoch
  restored, final refit for the mean inner best epoch, one CPU thread, torch reseeded per fit.
- **Seeds 0–4, one dev row each.** The headline for PBO and SPA is the 5-seed-average
  portfolio, and the seed range is always shown next to it. Counting seeds as trials (and
  reading DSR per seed or on the average) is Kouki's call at P8. Per seed, DSR passes 0.95 for
  3 of 5 expanding seeds and fails for 2, so a single-seed headline would be a lucky draw.
- **A9 rows are ablations, not trials.** They are logged in the dev phase with
  `ablation: "A9"` and left out of the trial set, PBO, SPA and T2.
- **Results (dev, net 10 bps).** LSTM expanding: 0.560 mean over seeds (0.523–0.606),
  seed-average 0.573. Rolling: 0.426. The comparators are ridge 0.550, momentum 0.582 and
  B0 0.518. SPA vs B0 p = 0.164 and PBO 0.147: no model beats buy-and-hold on dev.
- **A9 answer: the sequence adds nothing.** LSTM with L = 1 has the same seed-average (0.573).
  Paired by seed, the full LSTM minus L = 1 averages −0.005 Sharpe, with signs mixed.
  The gain from history goes to XGBoost instead (0.445 → 0.532 with 4 lags).
- **Tried to break it.** The LSTM's daily net return correlates 0.94 with B0. On [B0 excess,
  momentum − B0] it loads 1.01 and 0.49, and its alpha is 0.48 %/yr (NW t 0.60). It is a
  market portfolio with a half-weight momentum tilt. Its edge over B0 comes from the 1990s,
  and in 2010–16 it trails both B0 and momentum.
- **Execution:** 21 runs as 7 single-thread workers from a frozen code snapshot, each writing
  its own log. Rows were merged into experiments.jsonl in job order after matching each to its
  planned config hash. The GPU was not used: the CPU torch build is pinned (determinism, N28),
  and switching devices mid-study would have made the seeds non-reproducible across schemes.

## P8 — ablations (in progress; written 2026-12-03)

- **A8 (raw label instead of the per-date demeaned target) is reported as degenerate, with no
  number** (Kouki, 2026-12-03). It changes one thing only: the fitted target is the raw
  holding-period return, not the return minus that week's cross-industry average. Timing,
  folds, purge, features and tuning are unchanged. On dev, 55.3 % of the raw label's variance
  is the week's common move (135,980 labels). XGBoost spends its splits on that: the
  early-stopped trees split mostly on the three date-level market features (median 84 % of
  splits) and stop after 0–1 trees in one inner year. In 21 of 36 inner fits every industry
  gets the same score on every date, so the rank IC is undefined. The pre-registered tuner
  voids a config with any undefined inner year (NaN never wins), and in fold 1 (test 1980) all
  12 configs are void, so the run stops. Changing the tuner to give it a number was rejected:
  on weeks with identical scores the top quintile would be picked by the name tie-break, and
  the Sharpe would mean nothing. Answer to A8: without demeaning, XGBoost learns market
  timing, not a ranking; the demeaned target is necessary. Evidence (every inner fit of the
  failing fold): `results/ablations/A8_degenerate_tuning.jsonl`.
- **Ablation and sensitivity results** (dev OOS 1980–2016, net 10 bps, paired-bootstrap
  difference vs XGB primary 0.445, 95 % CI; T4 / T5). **They never change the frozen config**
  (PREREG §9). A1 rolling −0.025 [−0.145, 0.095]. A2 quarterly refit +0.007 [−0.067, 0.082].
  A3 no momentum features −0.034 [−0.156, 0.089]: the IC falls from 0.0286 to 0.0186, but the
  Sharpe barely moves. A4 no market features +0.083 [−0.007, 0.173]. A5 inverse-vol +0.025
  [−0.014, 0.065]. A6 buy/hold band +0.073 [0.035, 0.111]: turnover 19.1 → 14.2, break-even
  6.5 → 10.0 bps. A7 long-short −0.538 [−0.969, −0.117] (net −0.093). A10 tercile +0.059
  [0.001, 0.118]. Lag 2: +0.073 [−0.022, 0.165]. Wednesday: +0.108 [0.004, 0.212]. For B3
  momentum, the lag / day changes stay within ±0.015, all CIs spanning 0. Three of the 13
  CIs exclude 0; none is adjusted for multiple comparisons.
- **The pre-registered timing is the least favourable one tried, not a lucky one.** Both
  models score their lowest IC at lag 1 / Friday, which holds Monday close to Monday close:
  momentum 0.0361 vs 0.0391 / 0.0391 / 0.0390 at lag 0 / lag 2 / Wednesday; XGB 0.0286 vs
  0.0339 / 0.0345 / 0.0432. This is not a code-version artefact: the P5 momentum row was
  re-run on the P8 code (scratch log, not a trial) and reproduced every metric to the last
  digit. XGB rows that change only the portfolio (A5, A6, A7, A10) reproduce its 0.0286.
- **Break-even cost vs B0 (PREREG §6), dev:** XGB primary 6.5 bps, below the 10 bps H5 bar,
  so H5 already fails on dev. Ridge 11.6, LSTM seed average 13.3, B3 momentum 20.0.

## R5 — freeze (2026-12-03)

- `configs/final.yaml` is **generated** by `tasks.py freeze` and checked by
  `edge_autopsy.freeze.verify_final`, which rebuilds it from current inputs and refuses any
  difference. P9 must call it before unsealing. It pins:
  - the 19 hold-out runs: every non-ablation dev row (B0–B4, ridge and XGB × expanding /
    rolling, LSTM × 2 schemes × 5 seeds), each with its dev config_hash. Today's `base.yaml`
    reproduces all 19 hashes;
  - primary = XGB expanding; benchmark B0; H2 hurdle B3;
  - the pre-registration sha256 and the data manifest hash.
- **Trial count: N_fits = 29,803 (headline, P8-1), N_configs = 269**, from 43 distinct dev rows,
  24 of them ablation / sensitivity rows (P8-3). A8 is not in N: it has no row, because the
  tuner stopped in fold 1. Counting its 12 configs × 3 inner fits would add 1 row + 36 fits,
  giving N_fits = 29,840. N enters the DSR through √(2 ln N), which would rise by 0.006 %.
  **Kouki, 2026-12-03: "leave it".** N counts logged trials only. A8's attempt is documented
  here and in `results/ablations/A8_degenerate_tuning.jsonl`, not counted.
- **Frozen at commit `4caa2b77d71724e927324294412c81081446c207` with N = 29,803** (commit by Kouki;
  hash given 2026-12-03; Claude makes no commits).

## P9 — hold-out runner (built 2026-12-03; hold-out still sealed)

- **One run, by construction.** `tasks.py unseal` runs only the 19 runs pinned in
  `configs/final.yaml`. Before the guard opens, it checks that the freeze verifies and that
  today's code plans every pinned config_hash: B0–B4 via `baselines_dev.baseline_params`, the
  learned models via `planned_hash`. Each job is claimed atomically
  (`holdout_workers/<job>.claim`, `open(..., "x")`), so no relaunch or parallel worker can
  start it twice. A claim with no logged row stops the run and leaves the decision to Kouki
  (P8-6).
- **B0–B4 are logged together or not at all**, so a crash mid-batch leaves nothing to
  hand-edit.
- **The merge refuses mixed provenance.** All 19 rows must share one `code_hash`, carry the
  pinned `data_manifest_hash`, and share one eval window. A rerun on patched code therefore
  shows up as a disclosed second row (P8-6), never as a silent mix.
- **First hold-out row wins** (`tables._dev_rows`, phase `holdout`). A later row for the same
  config never replaces the headline. Dev keeps "latest identical re-run".
- **Sealed pre-flight** (`tasks.py unseal-check`) re-runs B0–B4 on dev under today's code and
  requires their logged metrics exactly (rel 1e-12). Run on 2026-12-03: 19 pinned runs, 15 jobs,
  5/5 baselines reproduced, log unchanged.
- **Hold-out DSR:** N = dev N_fits (29,803), V[SR] from the dev trials. The hold-out rows are
  the frozen choice, not a new trial population (PREREG §8 "N = all logged trials").
- **Waterfall lag-0 bar** re-executes the frozen run's saved hold-out scores with a same-day
  fill (an infeasible reference). Guard: the lag-1 replay must reproduce the logged daily
  file to 1e-12.
- **Verdict wording:** "positive" = H1, H3 and H5 all pass. "negative" = the H3 CI vs B0 lies
  wholly below 0. Otherwise "null". The sentence names every failed clause and only those
  (PREREG §10).
