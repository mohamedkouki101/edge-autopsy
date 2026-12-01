"""Cross-platform task runner (Windows has no `make`). Usage: `uv run python tasks.py <task>`.

Tasks mirror the Makefile targets in PLAN §4. Later phases add dev, leaklab, unseal, etf,
figures and app.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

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
    from edge_autopsy.reports.stats_table import dev_stats
    from edge_autopsy.reports.tables import to_markdown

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
    s = summary
    md = (
        f"Dev OOS {s['eval'][0]} .. {s['eval'][1]} (T = {s['T']} days), net at base cost, "
        f"{s['reps']:,} stationary-bootstrap reps, seed {s['seed']}; generated by "
        "`tasks.py dev-stats` from experiments.jsonl.\n\n"
        "Sharpe, CI and diff are annualised (sqrt 252); PSR / DSR use per-period Sharpe. "
        f"DSR N readings: configs N = {s['N_configs']}, fits N = {s['N_fits']} "
        "(both reported; the choice is Kouki's at P8).\n\n"
        + to_markdown(table)
        + f"\nPBO (CSCV, 16 blocks, {s['pbo_n_splits']:,} splits, {s['n_rows']} dev rows): "
        f"**{s['pbo']:.3f}** (paper-literal <= 0: {s['pbo_paper']:.3f}; tied share "
        f"{s['pbo_share_tied']:.3f}).\n\n"
        f"SPA vs {s['benchmark']} (mean net daily return, losses = -returns): consistent p = "
        f"**{s['spa_pvalue']:.3f}** (lower {s['spa_pvalues']['lower']:.3f}, upper "
        f"{s['spa_pvalues']['upper']:.3f}); StepM superior at 5 %: "
        f"{', '.join(s['spa_superior']) or 'none'}.\n"
    )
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
    p.add_argument("--log", default=None, help="lstm: write rows here instead of the log")
    args = p.parse_args(argv)
    return TASKS[args.task](args)


if __name__ == "__main__":
    raise SystemExit(main())
