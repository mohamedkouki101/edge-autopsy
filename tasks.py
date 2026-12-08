"""Cross-platform task runner (Windows has no `make`). Usage: `uv run python tasks.py <task>`.

Tasks mirror the Makefile targets in PLAN §4. Later phases add dev, leaklab, unseal, etf,
figures and app.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent


def _run(cmd: list[str]) -> int:
    print("+", " ".join(cmd), flush=True)
    return subprocess.call(cmd, cwd=ROOT)


def task_setup(_: argparse.Namespace) -> int:
    return _run(["uv", "sync", "--frozen", "--extra", "dev"])


def task_test(_: argparse.Namespace) -> int:
    return _run([sys.executable, "-m", "pytest", "-m", "not slow and not network"])


def task_test_all(_: argparse.Namespace) -> int:
    return _run([sys.executable, "-m", "pytest"])


def task_lint(_: argparse.Namespace) -> int:
    rc = _run([sys.executable, "-m", "ruff", "check", "."])
    return rc or _run([sys.executable, "-m", "ruff", "format", "--check", "."])


def task_data(args: argparse.Namespace) -> int:
    from edge_autopsy.data.build import build_all

    build_all(ROOT, offline=args.offline, refresh=args.refresh)
    return 0


def task_baselines(_: argparse.Namespace) -> int:
    """B5: baselines B0-B4 on the dev period (<= 2016-12-31); appends to experiments.jsonl."""
    from edge_autopsy.baselines_dev import run_baselines
    from edge_autopsy.config import load_config
    from edge_autopsy.data.download import manifest_hash

    cfg = load_config(ROOT / "configs" / "base.yaml")
    rows = run_baselines(
        cfg,
        ROOT / "data" / "processed" / "panel.parquet",
        ROOT / "experiments.jsonl",
        ROOT / "results",
        data_version=manifest_hash(ROOT / "data" / "raw"),
    )
    cols = [
        "model",
        "sharpe_gross",
        "sharpe_net",
        "ann_return_net",
        "ann_vol",
        "mdd",
        "turnover_ann",
        "hit_rate_vs_b0",
        "ic_mean",
        "ic_t_nw",
    ]
    print(" | ".join(cols))
    for r in rows:
        print(" | ".join(f"{r[c]:.4f}" if isinstance(r[c], float) else str(r[c]) for c in cols))
    return 0


def task_prereg(_: argparse.Namespace) -> int:
    """V1: check PREREGISTRATION.md against PREREGISTRATION.lock (fails on any edit)."""
    from edge_autopsy.prereg import PreregError, verify

    try:
        h = verify(ROOT / "PREREGISTRATION.md", ROOT / "PREREGISTRATION.lock")
    except PreregError as e:
        print(f"NOT verified: {e}")
        return 1
    print(f"PREREGISTRATION.md verified: sha256 {h}")
    return 0


def task_splits(_: argparse.Namespace) -> int:
    """V2: print the purged walk-forward folds on the dev period (expanding and rolling)."""
    from edge_autopsy.config import load_config
    from edge_autopsy.data.calendar import rebalance_dates
    from edge_autopsy.data.load import load_universe
    from edge_autopsy.splits import split_diagram, walk_forward

    cfg = load_config(ROOT / "configs" / "base.yaml")
    sp = cfg.split
    u = load_universe(
        ROOT / "data" / "processed" / "panel.parquet",
        cfg.universe,
        end=sp.dev_test_end,
        holdout_start=sp.holdout_start,
    )
    days = u.returns.index
    weekly = rebalance_dates(days, cfg.rebalance_freq)
    weekly = weekly[weekly >= str(cfg.data.sample_start)]
    for scheme in ("expanding", "rolling"):
        folds = walk_forward(weekly, days, sp.model_copy(update={"scheme": scheme}))
        print(
            f"\n== {scheme}: {len(folds)} folds, refit every {sp.refit_every} rebalances, "
            f"purge {sp.purge_days} trading days, embargo {sp.embargo_weeks} week(s) =="
        )
        print(split_diagram(folds))
    return 0


def task_dev_models(_: argparse.Namespace) -> int:
    """M3: ridge + XGB, expanding + rolling, dev 1980-2016; 4 pre-registered dev trials."""
    from edge_autopsy.config import load_config
    from edge_autopsy.data.download import manifest_hash
    from edge_autopsy.dev_models import run_dev_models

    cfg = load_config(ROOT / "configs" / "base.yaml")
    rows = run_dev_models(
        cfg,
        ROOT / "data" / "processed" / "panel.parquet",
        ROOT / "experiments.jsonl",
        ROOT / "results",
        data_version=manifest_hash(ROOT / "data" / "raw"),
    )
    for r in rows:
        m = r["metrics"]
        print(
            f"{r['model']:6s} {r['split']['scheme']:9s} ic={m['ic_mean']:.4f} "
            f"t={m['ic_t_nw']:.2f} sharpe_net={m['sharpe_net']:.3f} run={r['run_id']}"
        )
    return 0


def task_dev_table(_: argparse.Namespace) -> int:
    """M4: dev-OOS table (all dev rows, cost grid) -> results/tables/dev_oos.{md,csv}."""
    from edge_autopsy.config import load_config
    from edge_autopsy.data.load import load_universe
    from edge_autopsy.reports.tables import cost_grid_table, to_markdown

    cfg = load_config(ROOT / "configs" / "base.yaml")
    sp = cfg.split
    u = load_universe(
        ROOT / "data" / "processed" / "panel.parquet",
        cfg.universe,
        end=sp.dev_test_end,
        holdout_start=sp.holdout_start,
    )
    t = cost_grid_table(ROOT / "experiments.jsonl", ROOT, u.rf, cfg.costs.grid_bps)
    out = ROOT / "results" / "tables"
    out.mkdir(parents=True, exist_ok=True)
    t.to_csv(out / "dev_oos.csv", index=False)
    md = to_markdown(t)
    (out / "dev_oos.md").write_text(
        f"Dev OOS {sp.dev_test_start} .. {sp.dev_test_end}; net Sharpe at per-side cost "
        "(bps); generated by `tasks.py dev-table` from experiments.jsonl.\n\n" + md,
        encoding="utf-8",
    )
    print(md)
    return 0


def task_dev_stats(_: argparse.Namespace) -> int:
    """S6: dev statistics (CIs, PSR, Lo, DSR both N readings, PBO, SPA vs B0), 10,000 reps
    -> results/tables/dev_stats.{md,csv,json}."""
    import json

    from edge_autopsy.config import load_config
    from edge_autopsy.data.load import load_universe
    from edge_autopsy.reports.stats_table import dev_stats, markdown

    cfg = load_config(ROOT / "configs" / "base.yaml")
    sp = cfg.split
    u = load_universe(
        ROOT / "data" / "processed" / "panel.parquet",
        cfg.universe,
        end=sp.dev_test_end,
        holdout_start=sp.holdout_start,
    )
    table, summary = dev_stats(ROOT / "experiments.jsonl", ROOT, u.rf, seed=cfg.seed)
    out = ROOT / "results" / "tables"
    out.mkdir(parents=True, exist_ok=True)
    table.to_csv(out / "dev_stats.csv", index=False)
    (out / "dev_stats.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    md = markdown(table, summary)
    (out / "dev_stats.md").write_text(md, encoding="utf-8")
    print(md)
    return 0


def task_leaklab(args: argparse.Namespace) -> int:
    """P6 L1: run the leaks (XGBoost primary, phase=leaklab) not yet in the log. L1 first
    checks that replaying the honest scores reproduces the honest run bit for bit."""
    import dataclasses
    import json
    import tempfile

    import pandas as pd
    import yaml

    from edge_autopsy import leaklab
    from edge_autopsy.config import load_config
    from edge_autopsy.data.download import manifest_hash
    from edge_autopsy.models.xgb import xgb_model
    from edge_autopsy.runner import run_experiment

    cfg = load_config(ROOT / "configs" / "base.yaml")
    log, results = ROOT / "experiments.jsonl", ROOT / "results"
    panel = ROOT / "data" / "processed" / "panel.parquet"
    version = manifest_hash(ROOT / "data" / "raw")
    honest = leaklab.honest_row(log)
    done = leaklab.logged_leaks(log)
    kw = dict(panel_path=panel, log_path=log, results_dir=results, data_version=version)
    for kind in [k.strip() for k in args.leaks.split(",") if k.strip()]:
        spec = yaml.safe_load((ROOT / "configs" / "leaklab" / f"{kind}.yaml").read_text())
        lk = leaklab.leak(spec["leak"])
        if kind == "L6":  # 24 runs on the pseudo-hold-out; the leak is picking the best
            have = set()
            for rid in done.get("L6", []):
                r = next(x for x in leaklab._log_rows(log) if x["run_id"] == rid)
                have.add((r["split"]["scheme"], json.dumps(r["params"]["grid"], sort_keys=True)))
            for i, (c, m) in enumerate(leaklab.best_of_n_specs(cfg, xgb_model(cfg)), 1):
                key = (c.split.scheme, json.dumps(m.configs, sort_keys=True))
                if key in have:
                    continue
                row = run_experiment(
                    c, m, config_path="configs/leaklab/L6.yaml", phase="leaklab", leak=lk,
                    notes=f"L6 trial {i}/24: {lk.description}", **kw,
                )  # fmt: skip
                mm = row["metrics"]
                print(f"L6 {i:2d}/24 {c.split.scheme:9s} {m.configs[0]} net "
                      f"{mm['sharpe_net']:.3f} ic {mm['ic_mean']:.4f}", flush=True)  # fmt: skip
            continue
        if kind in done:
            print(f"{kind}: already logged as {done[kind]}, skipped", flush=True)
            continue
        if lk.replay:
            replay = leaklab.replay_model(ROOT, honest)
            with tempfile.TemporaryDirectory() as tmp:
                chk = run_experiment(
                    cfg, replay, panel_path=panel, log_path=Path(tmp) / "e.jsonl",
                    results_dir=Path(tmp) / "results", data_version=version,
                    config_path="replay-check", phase="exploratory",
                )  # fmt: skip
                lo, hi = honest["split"]["eval"]
                a = pd.read_parquet(ROOT / honest["results_path"] / "daily.parquet").loc[lo:hi]
                b = pd.read_parquet(Path(tmp) / chk["results_path"] / "daily.parquet").loc[lo:hi]
                pd.testing.assert_frame_equal(a, b, check_exact=True)
            print(f"{kind}: replay of {honest['run_id']} reproduces it exactly", flush=True)
            leaky_cfg = leaklab.leaky_cfg(cfg, lk)
            model = dataclasses.replace(replay, name=f"{replay.name}+{kind}")
        else:
            leaky_cfg, model, lk = leaklab.inject(kind, cfg, xgb_model(cfg))
        row = run_experiment(
            leaky_cfg, model, config_path=f"configs/leaklab/{kind}.yaml", phase="leaklab",
            leak=lk, notes=f"{kind}: {lk.description}; honest = {honest['run_id']}", **kw,
        )  # fmt: skip
        m = row["metrics"]
        print(
            f"{kind}: gross {m['sharpe_gross']:.3f} net {m['sharpe_net']:.3f} "
            f"ic {m['ic_mean']:.4f} t {m['ic_t_nw']:.2f} run={row['run_id']}",
            flush=True,
        )
    return 0


def task_leaklab_report(_: argparse.Namespace) -> int:
    """P6 L3: leak-lab inflation table (T3) + bars (F5) from the run log."""
    import pandas as pd

    from edge_autopsy.config import load_config
    from edge_autopsy.data.load import load_universe
    from edge_autopsy.leaklab import PENDING
    from edge_autopsy.reports.figures import leak_bars
    from edge_autopsy.reports.leak_table import leak_table
    from edge_autopsy.reports.tables import to_markdown

    cfg = load_config(ROOT / "configs" / "base.yaml")
    sp = cfg.split
    u = load_universe(
        ROOT / "data" / "processed" / "panel.parquet",
        cfg.universe,
        end=sp.dev_test_end,
        holdout_start=sp.holdout_start,
    )
    from edge_autopsy.data.calendar import rebalance_dates
    from edge_autopsy.labels import build_labels

    weekly = rebalance_dates(u.returns.index, cfg.rebalance_freq)
    weekly = weekly[weekly >= pd.Timestamp(cfg.data.sample_start)]  # exactly as the runner
    labels = build_labels(u.returns, cfg.horizon, cfg.lag, rebalance=weekly)
    t = leak_table(ROOT / "experiments.jsonl", ROOT, u.rf, labels=labels)
    tables, figures = ROOT / "results" / "tables", ROOT / "results" / "figures"
    tables.mkdir(parents=True, exist_ok=True)
    figures.mkdir(parents=True, exist_ok=True)
    t.to_csv(tables / "leaklab.csv", index=False)
    shown = t.drop(columns=["description"])
    pending = "".join(f"- {k} not run: {v}.\n" for k, v in PENDING.items())
    md = (
        f"Leak lab, dev OOS {sp.dev_test_start} .. {sp.dev_test_end}, XGBoost primary "
        "(expanding), net at 10 bps; generated by `tasks.py leaklab-report` from "
        "experiments.jsonl. x_* = leaky / honest (blank if the honest value is <= 0). DSR "
        "deflated with the dev trial set under both N readings.\n\n"
        + to_markdown(shown)
        + "\n"
        + "".join(f"- {r.row}: {r.description}\n" for r in t.itertuples())
        + pending
    )
    (tables / "leaklab.md").write_text(md, encoding="utf-8")
    leak_bars(t, figures / "f5_leaklab.png")
    print(md)
    return 0


def task_lstm(args: argparse.Namespace) -> int:
    """P7 N3 + N4: LSTM seeds x schemes (dev trials) and the A9 fairness ablation, in
    `dev_models.p7_jobs` order. Runs whose config_hash is already in experiments.jsonl (or in
    --log) are skipped, so the batch resumes after a crash. --log writes rows to another file
    (one per parallel worker; rows are appended to experiments.jsonl verbatim afterwards)."""
    import json
    import time

    from edge_autopsy.config import load_config
    from edge_autopsy.data.download import manifest_hash
    from edge_autopsy.dev_models import p7_jobs, planned_hash, run_dev_models

    cfg = load_config(ROOT / "configs" / "base.yaml")
    main_log = ROOT / "experiments.jsonl"
    log = Path(args.log) if args.log else main_log
    done = set()
    for f in {main_log, log}:
        if f.exists():
            done |= {json.loads(x)["config_hash"] for x in f.read_text("utf-8").splitlines()}
    seeds = tuple(int(s) for s in args.seeds.split(","))
    jobs = p7_jobs(tuple(args.parts.split(",")), seeds, tuple(args.schemes.split(",")))
    version = manifest_hash(ROOT / "data" / "raw")
    for j in jobs:
        tag = f"{j.name} {j.scheme} seed={j.seed} ablation={j.ablation}"
        if planned_hash(cfg, j.build, j.scheme, j.seed) in done:
            print(f"skip (logged): {tag}", flush=True)
            continue
        t0 = time.time()
        (r,) = run_dev_models(
            cfg, ROOT / "data" / "processed" / "panel.parquet", log, ROOT / "results",
            data_version=version, models=(j.build,), schemes=(j.scheme,),
            seeds=None if j.seed is None else (j.seed,), ablation=j.ablation,
        )  # fmt: skip
        m = r["metrics"]
        print(
            f"{tag}: ic={m['ic_mean']:.4f} t={m['ic_t_nw']:.2f} gross={m['sharpe_gross']:.3f} "
            f"net={m['sharpe_net']:.3f} run={r['run_id']} ({time.time() - t0:.0f} s)",
            flush=True,
        )
    return 0


def task_lstm_report(_: argparse.Namespace) -> int:
    """P7 N3/N4: seed spread table (mean, min, max over seeds + seed-average portfolio) for
    every learned dev model, A9 rows tagged -> results/tables/lstm_seeds.{md,csv}."""
    from edge_autopsy.config import load_config
    from edge_autopsy.data.load import load_universe
    from edge_autopsy.reports.seed_table import seed_table
    from edge_autopsy.reports.tables import to_markdown

    cfg = load_config(ROOT / "configs" / "base.yaml")
    sp = cfg.split
    u = load_universe(
        ROOT / "data" / "processed" / "panel.parquet",
        cfg.universe,
        end=sp.dev_test_end,
        holdout_start=sp.holdout_start,
    )
    t = seed_table(ROOT / "experiments.jsonl", ROOT, u.rf)
    out = ROOT / "results" / "tables"
    out.mkdir(parents=True, exist_ok=True)
    t.to_csv(out / "lstm_seeds.csv", index=False)
    show = t.drop(columns=["run_ids"])
    md = to_markdown(show)
    (out / "lstm_seeds.md").write_text(
        f"Dev OOS {sp.dev_test_start} .. {sp.dev_test_end}; mean / min / max over seeds, net at "
        "the base 10 bps; avg_* = Sharpe of the seed-average portfolio; [A9] = fairness "
        "ablation (not a dev trial); generated by `tasks.py lstm-report`.\n\n" + md,
        encoding="utf-8",
    )
    print(md)
    return 0


def task_ablations(args: argparse.Namespace) -> int:
    """P8 R2 + R4: pre-registered ablations A2-A8, A10 (XGB, expanding) and the lag /
    rebalance-day sensitivities (XGB + B3 momentum), one YAML each in configs/experiments,
    in `ablations.p8_jobs` order. Logged hashes (experiments.jsonl or --log) are skipped.
    --only A3,S-lag0 restricts to those ids; --log writes rows to another file (one per
    parallel worker; appended to experiments.jsonl verbatim afterwards)."""
    import json
    import time

    from edge_autopsy.ablations import build_spec, p8_jobs, planned_hash
    from edge_autopsy.data.download import manifest_hash
    from edge_autopsy.runner import run_experiment

    main_log = ROOT / "experiments.jsonl"
    log = Path(args.log) if args.log else main_log
    done = set()
    for f in {main_log, log}:
        if f.exists():
            done |= {json.loads(x)["config_hash"] for x in f.read_text("utf-8").splitlines()}
    only = set(args.only.split(",")) if args.only else None
    jobs = [j for j in p8_jobs() if only is None or j.ablation in only]
    if only is not None and {j.ablation for j in jobs} != only:
        raise SystemExit(f"unknown ablation id(s): {sorted(only - {j.ablation for j in jobs})}")
    version = manifest_hash(ROOT / "data" / "raw")
    for j in jobs:
        tag = f"{j.ablation} {j.model}"
        spec = build_spec(j.cfg, j.meta, j.model)
        if planned_hash(j.cfg, spec) in done:
            print(f"skip (logged): {tag}", flush=True)
            continue
        t0 = time.time()
        r = run_experiment(
            j.cfg, spec, panel_path=ROOT / "data" / "processed" / "panel.parquet",
            log_path=log, results_dir=ROOT / "results", data_version=version,
            config_path=j.path.relative_to(ROOT).as_posix(), phase="dev",
            pre_registered=True, notes=f"{tag}: PREREG §9 ({j.path.name})",
            ablation=j.ablation,
        )  # fmt: skip
        m = r["metrics"]
        ic = "—" if m["ic_mean"] is None else f"{m['ic_mean']:.4f}"
        print(
            f"{tag}: ic={ic} gross={m['sharpe_gross']:.3f} net={m['sharpe_net']:.3f} "
            f"turnover={m['turnover_ann']:.1f} run={r['run_id']} ({time.time() - t0:.0f} s)",
            flush=True,
        )
    return 0


def task_p8_report(_: argparse.Namespace) -> int:
    """P8 tables: T4 ablations, T5 costs / borrow + lag / rebalance day, T6 regimes, T7 factor
    attribution -> results/tables/t4_ablations, t5_costs, t5_sensitivity, t6_regimes,
    t7_attribution (.md + .csv). Dev only (1980-2016); 10,000 bootstrap reps."""
    from edge_autopsy.attribution import load_factors
    from edge_autopsy.config import load_config
    from edge_autopsy.data.calendar import rebalance_dates
    from edge_autopsy.data.load import load_universe
    from edge_autopsy.labels import build_labels
    from edge_autopsy.models.baselines import momentum_12_1_score
    from edge_autopsy.regimes import regime_table
    from edge_autopsy.reports import p8_tables as p8
    from edge_autopsy.reports.tables import to_markdown

    cfg = load_config(ROOT / "configs" / "base.yaml")
    sp, log = cfg.split, ROOT / "experiments.jsonl"
    u = load_universe(
        ROOT / "data" / "processed" / "panel.parquet", cfg.universe,
        end=sp.dev_test_end, holdout_start=sp.holdout_start,
    )  # fmt: skip
    weekly = rebalance_dates(u.returns.index, cfg.rebalance_freq)
    weekly = weekly[weekly >= pd.Timestamp(cfg.data.sample_start)]
    labels = build_labels(u.returns, cfg.horizon, cfg.lag, rebalance=weekly)
    mom = momentum_12_1_score(u.returns, *cfg.features.mom_12_1).loc[weekly]
    mom = mom.where(u.available.loc[weekly])
    series, ics = p8.headline(log, ROOT, u.rf, labels, rule_scores={"momentum_12_1": mom})
    b0 = series["B0 equal weight"]
    mkt = u.mkt.loc[pd.Timestamp(cfg.data.sample_floor) :]
    factors = load_factors(
        ROOT / "data" / "processed" / "ff_factors_daily.parquet",
        end=sp.dev_test_end, holdout_start=sp.holdout_start,
    )  # fmt: skip
    seed = cfg.seed
    tables = {
        "t4_ablations": p8.ablation_table(log, ROOT, u.rf, seed=seed),
        "t5_costs": p8.cost_borrow_table(log, ROOT, u.rf, cfg.costs.grid_bps),
        "t5_sensitivity": p8.sensitivity_table(log, ROOT, u.rf, seed=seed),
        "t6_regimes": regime_table(series, b0, u.rf.loc[b0.index], ics, mkt, seed=seed),
        "t7_attribution": p8.attribution_table(series, "B0 equal weight", factors, u.rf),
    }
    heads = {
        "t4_ablations": "T4 ablations (PREREG §9), dev OOS, net 10 bps. diff = paired "
        "stationary-bootstrap net-Sharpe difference vs the comparator `vs` (95 % CI). "
        "break_even_bps = cost at which net Sharpe = B0 net Sharpe (PREREG §6).",
        "t5_costs": "T5 cost and borrow sensitivity, dev OOS. net_<c>bps = net Sharpe at c "
        "bps per side; break_even_bps vs B0 (PREREG §6); net_borrow_<b>bps = long-short at "
        "10 bps with a borrow fee of b bps/yr (long-only rows: no borrow).",
        "t5_sensitivity": "T5 execution lag and rebalance day, dev OOS, net 10 bps; diff vs "
        "the same model at lag 1, Friday. Lag 0 is an infeasible reference (same-bar fill).",
        "t6_regimes": "T6 regimes (PLAN §8.3), dev OOS 1980-2016, descriptive only. Vol "
        "terciles from expanding thresholds (t-1), bull/bear = trailing 252-day market "
        "return, a day classified by the previous close's state; NBER ex-post. Sharpe CI = "
        "stationary bootstrap on the regime's days. Hold-out windows (2020, 2022) wait for P9.",
        "t7_attribution": "T7 factor attribution, dev OOS daily, OLS on Mkt-RF, SMB, HML, "
        "UMD with Newey-West t (lag floor(4 (T/100)^(2/9))). alpha_ann = intercept x 252.",
    }
    out = ROOT / "results" / "tables"
    out.mkdir(parents=True, exist_ok=True)
    for name, t in tables.items():
        t.to_csv(out / f"{name}.csv", index=False)
        md = heads[name] + " Generated by `tasks.py p8-report`.\n\n" + to_markdown(t)
        (out / f"{name}.md").write_text(md, encoding="utf-8")
        print(f"== {name} ({len(t)} rows)")
    from edge_autopsy.reports.figures import regime_dots

    figs = ROOT / "results" / "figures"
    figs.mkdir(parents=True, exist_ok=True)
    regime_dots(tables["t6_regimes"], figs / "f6_regimes.png")
    print(f"== {figs / 'f6_regimes.png'}")
    return 0


def task_freeze(_: argparse.Namespace) -> int:
    """R5: write configs/final.yaml from the log + base config (hold-out candidates with their
    dev config_hash, primary model, trial count N, pre-registration and data hashes). If it
    already exists it is never rewritten: it is verified against the current inputs."""
    from edge_autopsy.data.download import manifest_hash
    from edge_autopsy.freeze import build_final, verify_final, write_final

    final = ROOT / "configs" / "final.yaml"
    paths = {
        "base_path": ROOT / "configs" / "base.yaml", "log_path": ROOT / "experiments.jsonl",
        "prereg_doc": ROOT / "PREREGISTRATION.md", "prereg_lock": ROOT / "PREREGISTRATION.lock",
        "data_version": manifest_hash(ROOT / "data" / "raw"),
    }  # fmt: skip
    if final.exists():
        spec = verify_final(final, **paths)
        print(f"verified {final.name} (frozen {spec['frozen_on']})")
    else:
        spec = build_final(**paths)
        write_final(final, spec)
        print(f"wrote {final.name}")
    n = spec["trial_count"]
    print(
        f"{len(spec['holdout_runs'])} hold-out runs; primary {spec['primary']['model']} "
        f"({spec['primary']['scheme']}); N_fits = {n['N_fits']} (headline), N_configs = "
        f"{n['N_configs']}; {n['n_dev_rows']} dev rows incl. {n['n_ablation_rows']} ablation"
    )
    return 0


def _freeze_paths() -> dict:
    from edge_autopsy.data.download import manifest_hash

    return {
        "base_path": ROOT / "configs" / "base.yaml",
        "prereg_doc": ROOT / "PREREGISTRATION.md",
        "prereg_lock": ROOT / "PREREGISTRATION.lock",
        "data_version": manifest_hash(ROOT / "data" / "raw"),
    }


HOLDOUT_WORKERS = ROOT / "holdout_workers"  # the one directory every unseal worker writes to


def _holdout_paths() -> dict:
    return {
        "final_path": ROOT / "configs" / "final.yaml",
        "main_log": ROOT / "experiments.jsonl",
        "panel_path": ROOT / "data" / "processed" / "panel.parquet",
        **_freeze_paths(),
    }


def task_unseal_check(_: argparse.Namespace) -> int:
    """P9 pre-flight, sealed (dev data only): the freeze verifies, all 19 pinned hashes are
    planned by today's code, and B0-B4 re-run on dev reproduce their logged rows exactly.
    Run it right before setting UNSEAL."""
    import tempfile

    from edge_autopsy.holdout import preflight

    with tempfile.TemporaryDirectory() as tmp:
        r = preflight(scratch_dir=tmp, **_holdout_paths())
    print(f"pre-flight OK: {r['n_runs']} pinned runs in {r['n_jobs']} jobs; "
          f"{r['baselines_reproduced']} baselines reproduce their dev rows")  # fmt: skip
    return 0


def task_unseal(args: argparse.Namespace) -> int:
    """P9 H1: the single hold-out run of configs/final.yaml. Needs UNSEAL=I_ACCEPT (set by
    Kouki). --worker = this worker's name (its log is holdout_workers/<name>.jsonl; every
    worker shares that directory, and each job is claimed there before it runs); --only = job
    keys (`baselines`, `<model>:<scheme>:<seed>`). Never reruns a logged or claimed job."""
    import time

    from edge_autopsy.holdout import run_holdout, worker_log

    if not args.worker:
        raise SystemExit("unseal needs --worker <name>; rows are merged by holdout-merge")
    log = worker_log(HOLDOUT_WORKERS, args.worker)  # validates the name before any work
    HOLDOUT_WORKERS.mkdir(exist_ok=True)
    t0 = time.time()
    rows = run_holdout(results_dir=ROOT / "results", log_path=log,
                       only=args.only.split(",") if args.only else None,
                       **_holdout_paths())  # fmt: skip
    for r in rows:
        m = r["metrics"]
        ic = "—" if m.get("ic_mean") is None else f"{m['ic_mean']:.4f}"
        print(f"{r['model']} ({r['split']['scheme']}, seed {r['seed']}): ic={ic} "
              f"net={m['sharpe_net']:.3f} run={r['run_id']}", flush=True)  # fmt: skip
    print(f"{len(rows)} hold-out rows logged to {log.relative_to(ROOT)} ({time.time() - t0:.0f} s)")
    return 0


def task_holdout_merge(_: argparse.Namespace) -> int:
    """P9 H1: append the 19 hold-out rows from holdout_workers/*.jsonl to experiments.jsonl,
    in final.yaml order, once (refuses an incomplete or doubled set, or mixed code/data)."""
    from edge_autopsy.holdout import merge_holdout

    logs = sorted(HOLDOUT_WORKERS.glob("*.jsonl"))
    if not logs:
        raise SystemExit(f"no worker logs in {HOLDOUT_WORKERS.relative_to(ROOT)}/")
    added = merge_holdout(ROOT / "configs" / "final.yaml", logs, ROOT / "experiments.jsonl",
                          root=ROOT)  # fmt: skip
    print(f"merged {len(added)} hold-out rows from {len(logs)} worker logs")
    return 0


def task_holdout_report(_: argparse.Namespace) -> int:
    """P9 H2: T1 results/tables/holdout_stats, the waterfall + F1 and results/VERDICTS.md,
    from experiments.jsonl (needs UNSEAL=I_ACCEPT: it reads hold-out returns). The freeze is
    verified first; 10,000 bootstrap reps, base seed."""
    from edge_autopsy.config import load_config
    from edge_autopsy.data.load import load_universe
    from edge_autopsy.freeze import verify_final
    from edge_autopsy.reports.holdout_report import build_holdout_report

    log = ROOT / "experiments.jsonl"
    verify_final(ROOT / "configs" / "final.yaml", log_path=log, **_freeze_paths())
    cfg = load_config(ROOT / "configs" / "base.yaml")
    sp = cfg.split
    u = load_universe(ROOT / "data" / "processed" / "panel.parquet", cfg.universe,
                      end=sp.holdout_end, holdout_start=sp.holdout_start)  # fmt: skip
    final = ROOT / "configs" / "final.yaml"
    for p in build_holdout_report(log, ROOT, u, cfg, ROOT / "results", reps=10_000,
                                  seed=cfg.seed, final_path=final):  # fmt: skip
        print(f"== {p.relative_to(ROOT)}")
    print((ROOT / "results" / "VERDICTS.md").read_text(encoding="utf-8"))
    return 0


TASKS = {
    "setup": task_setup,
    "test": task_test,
    "test-all": task_test_all,
    "lint": task_lint,
    "data": task_data,
    "baselines": task_baselines,
    "prereg": task_prereg,
    "splits": task_splits,
    "dev-models": task_dev_models,
    "dev-table": task_dev_table,
    "dev-stats": task_dev_stats,
    "leaklab": task_leaklab,
    "leaklab-report": task_leaklab_report,
    "lstm": task_lstm,
    "lstm-report": task_lstm_report,
    "ablations": task_ablations,
    "p8-report": task_p8_report,
    "freeze": task_freeze,
    "unseal-check": task_unseal_check,
    "unseal": task_unseal,
    "holdout-merge": task_holdout_merge,
    "holdout-report": task_holdout_report,
}


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("task", choices=sorted(TASKS))
    p.add_argument("--offline", action="store_true", help="data: never download; use data/raw")
    p.add_argument("--refresh", action="store_true", help="data: re-download even if present")
    p.add_argument("--leaks", default="L1,L4,L2,L3,L5,L2b,L6", help="leaklab: kinds, in run order")
    p.add_argument("--parts", default="n3,a9-nn,a9-xgb", help="lstm: n3, a9-nn, a9-xgb")
    p.add_argument("--seeds", default="0,1,2,3,4", help="lstm: seeds (ROADMAP N3: 0-4)")
    p.add_argument("--schemes", default="expanding,rolling", help="lstm: n3 schemes")
    p.add_argument("--log", default=None, help="lstm/ablations: worker log")
    p.add_argument("--worker", default=None, help="unseal: worker name (holdout_workers/<name>)")
    p.add_argument("--only", default=None, help="ablations: ids (A3,S-lag0); unseal: job keys")
    args = p.parse_args(argv)
    return TASKS[args.task](args)


if __name__ == "__main__":
    raise SystemExit(main())
