"""Run the jobs of one experiment: one worker of an array, a pilot, or everything sequentially.

    # worker i of M (array task): jobs i, i + M, i + 2M, ... of the list (sorted by estimated cost, so the
    # workers get a similar share); results that exist already are skipped, so a rerun resumes
    python -m tfmfs.cluster run --exp width_sweep --out <results dir> --worker $SLURM_ARRAY_TASK_ID --n-workers 200

    # pilot: time the k most expensive jobs of each method (results kept), then print a projection
    python -m tfmfs.cluster run --exp width_sweep --out <results dir> --pilot 1

    # status: done / failed / timed out / missing per method
    python -m tfmfs.cluster run --exp width_sweep --out <results dir> --status

``--ext`` uses the extension job list (``jobs_<exp>_ext.jsonl``: PACE / Kumo, see ``experiments.py``).
``--methods`` keeps only the jobs of the given methods (before the worker split), e.g. Kumo on GPU workers.

Each result is ``<out>/<exp>/<job id>.json``, written atomically. A failure writes ``status: error`` with the
traceback; ``--retry-errors`` runs those jobs again.
"""

from __future__ import annotations

import argparse
import json
import os
import time
import traceback
from collections import defaultdict
from pathlib import Path

from tfmfs.paths import RUNS

JOBS = Path(__file__).resolve().parent / "jobs"  # the frozen job lists (committed; see scripts.write_lists)
EXPERIMENTS = [
    "seed_stability",
    "width_sweep",
    "width_downstream",
    "noise_validity",
    "noise_validity_real",
    "cls_probe",
]


def read_jobs(exp: str, ext: bool = False, methods: list[str] | None = None) -> list[dict]:
    path = JOBS / f"jobs_{exp}{'_ext' if ext else ''}.jsonl"
    jobs = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    return [j for j in jobs if j.get("method") in methods] if methods else jobs


def _apply_caches() -> None:
    """Use the cluster's TabArena caches (configs/cluster.yaml), as the benchmark runs do, when present."""
    import tfmfs.selectarena  # noqa: F401  (SELECTARENA_REPO on sys.path)
    from selectarena.config import build_cache_config, load_cluster_config

    try:
        cluster = load_cluster_config()
    except (FileNotFoundError, OSError):
        return
    cfg = build_cache_config(cluster)
    if cfg is not None:
        cfg.apply()


def run_one(job: dict, out: Path, retry_errors: bool = False) -> dict | None:
    from tfmfs.cluster import experiments as E

    path = out / job["exp"] / f"{E.job_id(job)}.json"
    if path.exists():
        prev = json.loads(path.read_text())
        if prev.get("status") != "error" or not retry_errors:
            return None
    path.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()
    try:
        result = E.execute(job, out)
    except Exception:
        result = {"status": "error", "traceback": traceback.format_exc()}
    result = {
        "job": job,
        "host": os.uname().nodename,
        "wall_seconds": time.monotonic() - t0,
        "cpus": len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count(),
        **result,
    }
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(result))
    tmp.replace(path)
    return result


def status(exp: str, out: Path, ext: bool = False, methods: list[str] | None = None) -> None:
    from tfmfs.cluster import experiments as E

    counts: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    seconds: dict[str, list[float]] = defaultdict(list)
    for job in read_jobs(exp, ext, methods):
        key = job.get("method", exp)
        path = out / exp / f"{E.job_id(job)}.json"
        if not path.exists():
            counts[key]["missing"] += 1
            continue
        r = json.loads(path.read_text())
        counts[key][r.get("status", "?")] += 1
        seconds[key].append(r.get("wall_seconds", 0.0))
    for key, c in sorted(counts.items()):
        s = seconds[key]
        extra = f"  wall: total {sum(s) / 3600:.2f} h, max {max(s):.0f} s" if s else ""
        print(f"{key:20s} {dict(c)}{extra}")


def pilot(exp: str, out: Path, k: int, ext: bool = False, methods: list[str] | None = None) -> None:
    """Run the k most expensive jobs per method; project the total from measured / estimated time."""
    from tfmfs.cluster import experiments as E

    jobs = read_jobs(exp, ext, methods)
    by_method: dict[str, list[dict]] = defaultdict(list)
    for job in jobs:
        by_method[job.get("method", exp)].append(job)
    print(
        f"{'method':20s} {'jobs':>6s} {'est total h':>12s} {'pilot est s':>12s} {'pilot meas s':>13s} {'proj total h':>13s}"
    )
    grand = 0.0
    for method, js in by_method.items():
        js = sorted(js, key=E.estimate, reverse=True)
        est_total = sum(E.estimate(j) for j in js)
        est, meas = 0.0, 0.0
        for job in js[:k]:
            r = run_one(job, out)
            if r is None:  # done before: use the stored time
                r = json.loads((out / exp / f"{E.job_id(job)}.json").read_text())
            est += E.estimate(job)
            meas += r.get("wall_seconds", 0.0)
            if r.get("status") != "ok":
                print(f"  {E.job_id(job)}: {r.get('status')}")
        ratio = meas / est if est else 1.0
        proj = est_total * ratio / 3600
        grand += proj
        print(f"{method:20s} {len(js):6d} {est_total / 3600:12.2f} {est:12.0f} {meas:13.0f} {proj:13.2f}")
    print(f"projected total: {grand:.1f} CPU-node hours (per-method ratio measured/estimated applied)")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="python -m tfmfs.cluster run")
    parser.add_argument("--exp", required=True, choices=EXPERIMENTS)
    parser.add_argument("--out", type=Path, default=RUNS, help="results root (default: results/selectarena_runs)")
    parser.add_argument("--worker", type=int, default=None)
    parser.add_argument("--n-workers", type=int, default=1)
    parser.add_argument("--pilot", type=int, default=0)
    parser.add_argument("--status", action="store_true")
    parser.add_argument("--retry-errors", action="store_true")
    parser.add_argument("--ext", action="store_true", help="extension job list (PACE / Kumo)")
    parser.add_argument("--methods", nargs="+", help="only the jobs of these methods")
    parser.add_argument("--threads", type=int, default=None, help="torch threads (default: the CPUs available)")
    args = parser.parse_args(argv)

    if args.status:
        status(args.exp, args.out, args.ext, args.methods)
        return
    _apply_caches()
    import torch

    available = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 8)
    torch.set_num_threads(args.threads or available)
    if args.pilot:
        pilot(args.exp, args.out, args.pilot, args.ext, args.methods)
        return
    jobs = read_jobs(args.exp, args.ext, args.methods)
    mine = jobs if args.worker is None else jobs[args.worker :: args.n_workers]
    for i, job in enumerate(mine):
        r = run_one(job, args.out, retry_errors=args.retry_errors)
        if r is not None:
            print(f"[{i + 1}/{len(mine)}] {r['status']} {r['wall_seconds']:.1f}s {job}", flush=True)

