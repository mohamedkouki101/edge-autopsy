"""P9 H1 (ROADMAP): the single hold-out run of the frozen configuration (configs/final.yaml).

- The runs are exactly the 19 pinned in final.yaml (R5), never a hand-kept list.
- Before anything else: `verify_final` (nothing moved since the freeze), then the guard
  (UNSEAL=I_ACCEPT and an unchanged pre-registration).
- Single-shot: a hold-out row in the logs that is not pinned stops the run. A pinned run that
  is already logged is skipped, so a crashed batch resumes without a second look at anything.
- Learned models: the code's planned config_hash must equal the pinned one before the fit.
  Baselines (params live in `run_baselines`) are matched to their pins when they are merged.
- Parallel workers write their own logs (`log_path`), all in one directory: every `*.jsonl`
  there counts as logged, so no worker reruns another's job. `merge_holdout` appends the rows to the
  main log in final.yaml order once all 19 are present, and only once.
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from pathlib import Path

import yaml

from edge_autopsy.baselines_dev import BASELINES, baseline_hashes, run_baselines
from edge_autopsy.config import load_config
from edge_autopsy.dev_models import planned_hash, run_dev_models
from edge_autopsy.freeze import verify_final
from edge_autopsy.splits import holdout_guard


class HoldoutError(RuntimeError):
    """The hold-out run cannot start or a merge would break the single-shot rule."""


@dataclass(frozen=True)
class HoldoutJob:
    key: str  # "baselines" or "<model>:<scheme>:<seed>"
    hashes: tuple[str, ...]  # the pinned config_hashes this job logs
    model: str | None = None
    scheme: str | None = None
    seed: int | None = None


def default_builders() -> dict:
    from edge_autopsy.models.linear import ridge_model
    from edge_autopsy.models.lstm import lstm_model
    from edge_autopsy.models.xgb import xgb_model

    return {"ridge": ridge_model, "xgb": xgb_model, "lstm": lstm_model}


def _rows(path) -> list[dict]:
    p = Path(path)
    if not p.exists():
        return []
    return [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()]


def holdout_jobs(spec: dict, cfg, builders: dict) -> list[HoldoutJob]:
    runs = spec["holdout_runs"]
    rules = [r for r in runs if r["scheme"].startswith("none")]
    if sorted(r["model"] for r in rules) != sorted(BASELINES):
        raise HoldoutError(
            f"final.yaml rule rows {sorted(r['model'] for r in rules)} are not B0-B4 "
            f"{sorted(BASELINES)}: run_baselines runs all five together"
        )
    planned = baseline_hashes(cfg)
    for r in rules:
        if planned[r["model"]] != r["config_hash"]:
            raise HoldoutError(
                f"{r['model']}: run_baselines plans config_hash {planned[r['model']][:12]}…, "
                f"final.yaml pins {r['config_hash'][:12]}…"
            )
    jobs = [HoldoutJob("baselines", tuple(r["config_hash"] for r in rules))]
    for r in runs:
        if r["scheme"].startswith("none"):
            continue
        key = f"{r['model']}:{r['scheme']}:{r['seed']}"
        if r["model"] not in builders:
            raise HoldoutError(f"{key}: no builder for model {r['model']!r}")
        h = planned_hash(cfg, builders[r["model"]], r["scheme"], r["seed"])
        if h != r["config_hash"]:
            raise HoldoutError(
                f"{key}: the code plans config_hash {h[:12]}…, final.yaml pins "
                f"{r['config_hash'][:12]}…; the hold-out would not run the frozen config"
            )
        jobs.append(HoldoutJob(key, (h,), r["model"], r["scheme"], r["seed"]))
    return jobs


WORKER_NAME = re.compile(r"[A-Za-z0-9_-]+")


def worker_log(log_dir, name: str) -> Path:
    """The one place a worker's log lives: <log_dir>/<name>.jsonl (all workers share log_dir,
    so every claim and row is visible to every worker and to the merge)."""
    if not WORKER_NAME.fullmatch(name or ""):
        raise HoldoutError(f"worker name {name!r}: use letters, digits, '-' or '_' only")
    return Path(log_dir) / f"{name}.jsonl"


def _logged(main_log, log_path) -> set[str]:
    seen = {Path(main_log), Path(log_path), *Path(log_path).parent.glob("*.jsonl")}
    return {r["config_hash"] for f in seen for r in _rows(f) if r.get("phase") == "holdout"}


def preflight(*, final_path, base_path, main_log, prereg_doc, prereg_lock, data_version: str,
              panel_path, scratch_dir, builders: dict | None = None) -> dict:  # fmt: skip
    """Sealed check for the unseal day (reads dev data only): the freeze verifies, every
    pinned run (learned and B0-B4) is planned with its pinned hash, and the five baselines
    re-run on dev under today's code reproduce their logged dev metrics exactly."""
    spec = verify_final(final_path, base_path, main_log, prereg_doc, prereg_lock, data_version)
    cfg = load_config(base_path)
    jobs = holdout_jobs(spec, cfg, builders or default_builders())
    scratch = Path(scratch_dir)
    scratch.mkdir(parents=True, exist_ok=True)
    run_baselines(cfg, panel_path, scratch / "dev_baselines.jsonl", scratch / "results",
                  data_version, phase="dev")  # fmt: skip
    logged = {r["config_hash"]: r for r in _rows(main_log)
              if r.get("phase") == "dev" and not r.get("ablation")}  # fmt: skip
    for r in _rows(scratch / "dev_baselines.jsonl"):
        old = logged.get(r["config_hash"])
        if old is None or not _same_metrics(old["metrics"], r["metrics"]):
            raise HoldoutError(f"{r['model']}: today's code does not reproduce its dev row")
    return {"n_runs": len(spec["holdout_runs"]), "n_jobs": len(jobs), "baselines_reproduced": 5}


def _same_metrics(a: dict, b: dict) -> bool:
    if set(a) != set(b):
        return False
    for k in a:
        x, y = a[k], b[k]
        if isinstance(x, float) and isinstance(y, float):
            if not (math.isclose(x, y, rel_tol=1e-12, abs_tol=1e-15) or (x != x and y != y)):
                return False
        elif x != y:
            return False
    return True


def run_holdout(
    *,
    final_path,
    base_path,
    main_log,
    prereg_doc,
    prereg_lock,
    data_version: str,
    panel_path,
    results_dir,
    log_path,
    only=None,
    builders: dict | None = None,
    config_path: str = "configs/base.yaml",
) -> list[dict]:
    """Run the pinned jobs not yet logged (all, or the `only` keys) into `log_path`."""
    spec = verify_final(final_path, base_path, main_log, prereg_doc, prereg_lock, data_version)
    cfg = load_config(base_path)
    builders = builders or default_builders()
    jobs = holdout_jobs(spec, cfg, builders)  # every pin checked before the guard opens
    holdout_guard()
    keys = [j.key for j in jobs]
    if only is not None and (unknown := [k for k in only if k not in keys]):
        raise HoldoutError(f"unknown job key(s) {unknown}; final.yaml has {keys}")
    pinned = {r["config_hash"] for r in spec["holdout_runs"]}
    done = _logged(main_log, log_path)
    if stray := sorted(done - pinned):
        raise HoldoutError(
            f"hold-out rows not in final.yaml: {[h[:12] for h in stray]}; the hold-out is "
            "single-shot (P8-6): inspect them before anything else runs"
        )
    out = []
    for j in jobs:
        if only is not None and j.key not in only:
            continue
        have = [h in done for h in j.hashes]
        if all(have):
            continue
        if any(have):
            raise HoldoutError(f"{j.key}: {sum(have)} of {len(have)} rows already logged")
        claim = Path(log_path).parent / f"{j.key.replace(':', '_')}.claim"
        try:
            with claim.open("x", encoding="utf-8") as f:  # atomic: one worker per job, ever
                f.write(f"{Path(log_path).name}\n")
        except FileExistsError:
            raise HoldoutError(
                f"{j.key}: claim file {claim.name} exists but no row is logged: another worker "
                "is running it or crashed. Decide by hand (P8-6) before removing the claim."
            ) from None
        if all(h in _logged(main_log, log_path) for h in j.hashes):
            continue  # logged by another worker between the first check and the claim
        n0 = len(_rows(log_path))
        if j.model is None:
            run_baselines(cfg, panel_path, log_path, results_dir, data_version,
                          config_path=config_path, phase="holdout")  # fmt: skip
        else:
            run_dev_models(
                cfg, panel_path, log_path, results_dir, data_version,
                models=(builders[j.model],), schemes=(j.scheme,),
                seeds=None if j.seed == cfg.seed else (j.seed,),
                config_path=config_path, phase="holdout",
            )  # fmt: skip
        new = _rows(log_path)[n0:]
        if sorted(r["config_hash"] for r in new) != sorted(j.hashes):
            raise HoldoutError(f"{j.key}: logged hashes differ from final.yaml's pins")
        out += new
    return out


def check_merged(final_path, main_log) -> None:
    """ROADMAP H1 acceptance: the main log holds exactly one hold-out row per pinned run."""
    spec = yaml.safe_load(Path(final_path).read_text(encoding="utf-8"))
    pinned = [r["config_hash"] for r in spec["holdout_runs"]]
    got = [r["config_hash"] for r in _rows(main_log) if r.get("phase") == "holdout"]
    if missing := [h[:12] for h in pinned if h not in got]:
        raise HoldoutError(f"missing {len(missing)} of {len(pinned)} pinned hold-out rows")
    if len(got) != len(set(got)) or set(got) != set(pinned):
        raise HoldoutError("the main log's hold-out rows are not exactly the pinned set, once")


def merge_holdout(final_path, worker_logs, main_log, root=None) -> list[str]:
    """Append all 19 pinned hold-out rows from the worker logs to the main log, in final.yaml
    order. Refuses an incomplete set, duplicates, stray rows, a model mismatch, a missing
    daily file, or a main log that already has hold-out rows. Returns the hashes appended."""
    spec = yaml.safe_load(Path(final_path).read_text(encoding="utf-8"))
    pinned = [(r["config_hash"], r["model"]) for r in spec["holdout_runs"]]
    if any(r.get("phase") == "holdout" for r in _rows(main_log)):
        raise HoldoutError(f"{Path(main_log).name} already has hold-out rows (single-shot)")
    by: dict[str, dict] = {}
    for f in worker_logs:
        for r in _rows(f):
            if r.get("phase") != "holdout":
                raise HoldoutError(f"{Path(f).name}: row {r.get('run_id')} is not a hold-out row")
            if r["config_hash"] in by:
                raise HoldoutError(f"duplicate hold-out row for {r['config_hash'][:12]}…")
            by[r["config_hash"]] = r
    if stray := sorted(set(by) - {h for h, _ in pinned}):
        raise HoldoutError(f"rows not in final.yaml: {[h[:12] for h in stray]}")
    if missing := [m for h, m in pinned if h not in by]:
        raise HoldoutError(f"missing {len(missing)} of {len(pinned)} pinned runs: {missing}")
    for field, want in (("code_hash", None), ("data_manifest_hash", spec["data_manifest_hash"])):
        vals = {by[h].get(field) for h, _ in pinned}
        if len(vals) != 1 or (want is not None and vals != {want}):
            raise HoldoutError(f"hold-out rows disagree on {field}: {sorted(map(str, vals))}")
    if len({tuple(by[h]["split"]["eval"]) for h, _ in pinned}) != 1:
        raise HoldoutError("hold-out rows do not share one eval window")
    for h, model in pinned:
        r = by[h]
        if r["model"] != model:
            raise HoldoutError(f"{h[:12]}…: row model {r['model']!r}, final.yaml {model!r}")
        if root is not None and not (Path(root) / r["results_path"] / "daily.parquet").exists():
            raise HoldoutError(f"{r['run_id']}: no daily.parquet in {r['results_path']}")
    with Path(main_log).open("a", encoding="utf-8") as f:
        for h, _ in pinned:
            f.write(json.dumps(by[h]) + "\n")
    return [h for h, _ in pinned]
