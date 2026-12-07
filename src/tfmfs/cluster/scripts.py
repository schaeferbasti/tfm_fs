"""Job lists (``tfmfs/cluster/jobs/jobs_<exp>.jsonl``, committed) and SLURM / OAR array scripts.

    # the job lists (needs SELECTARENA_REPO for the real-data task ids and results/part0/tables/metafeatures.csv);
    # they are frozen: the pre-registered design is these files, so only rebuild them for a new experiment
    python -m tfmfs.cluster lists
    # the extension lists jobs_<exp>_ext.jsonl (PACE / Kumo; frozen too, task ids read from the frozen lists)
    python -m tfmfs.cluster lists --ext

    # on the cluster: an array script for one experiment, written to <out>/array_<exp>.<scheduler>.sh
    python -m tfmfs.cluster script width_sweep --scheduler oar --out <results dir> --python <venv>/bin/python \
        --workers 48 --cpus 8 --time 12:00:00 --selectarena-repo <SelectArena checkout> --extra ". /nfs/opt/env/env.sh"

    # an experiment that needs another one (width_downstream reads the width_sweep selections): the script first
    # checks that the other experiment has no missing or failed results and otherwise exits without work. Submit it
    # with a dependency on the running jobs of the other experiment (OAR: oarsub -a <job id> ...; SLURM:
    # --dependency=afterany:<id>).
    python -m tfmfs.cluster script width_downstream --require-complete width_sweep ...

    # extension arrays: --ext; --methods and --tag split methods across arrays, --resources sets OAR's -l
    # (Kumo ran with one whole A100 per worker: see the LISIC record in README.md)
    python -m tfmfs.cluster script width_sweep --ext --methods PACE-SIS PACE-DC PACE-HSIC --tag pace --scheduler oar ...

Jobs are sorted by estimated cost (descending), so the round-robin split of ``run --worker`` gives the workers
similar loads.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from tfmfs.cluster.runner import EXPERIMENTS, JOBS
from tfmfs.paths import ROOT, RUNS


def write_lists(ext: bool = False, only: list[str] | None = None, force: bool = False) -> None:
    """Write job lists. An existing list is frozen (result files are named by job id): it is never overwritten
    unless ``force``. ``only`` restricts to these experiments; new experiments live in ``NEW_BUILDERS``."""
    from tfmfs.cluster import experiments as E

    JOBS.mkdir(exist_ok=True)
    suffix = "_ext" if ext else ""
    builders = E.EXT_BUILDERS if ext else {**E.BUILDERS, **E.NEW_BUILDERS}
    for exp, build in builders.items():
        if only and exp not in only:
            continue
        if (JOBS / f"jobs_{exp}{suffix}.jsonl").exists() and not force:
            print(f"{exp}{suffix}: list exists (frozen), not rewritten")
            continue
        jobs = sorted(build(), key=E.estimate, reverse=True)
        ids = [E.job_id(j) for j in jobs]
        assert len(set(ids)) == len(ids), f"duplicate job ids in {exp}"
        (JOBS / f"jobs_{exp}{suffix}.jsonl").write_text("\n".join(json.dumps(j) for j in jobs) + "\n")
        total = sum(E.estimate(j) for j in jobs) / 3600
        print(f"{exp}{suffix}: {len(jobs)} jobs, estimated {total:.1f} CPU-node hours (8 CPUs)")


HEADER = {
    "slurm": """#!/bin/bash
#SBATCH --job-name=tfmfs_{name}
#SBATCH --partition={partition}
#SBATCH --cpus-per-task={cpus}
#SBATCH --mem={mem}
#SBATCH --time={time}
#SBATCH --array=0-{last}%{parallel}
#SBATCH --output={logs}/%A_%a.out
#SBATCH --error={logs}/%A_%a.err
""",
    "oar": """#!/bin/bash
#OAR -n tfmfs_{name}
#OAR -l {resources},walltime={time}
#OAR --array {workers}
#OAR -O {logs}/%jobid%.out
#OAR -E {logs}/%jobid%.err
""",
}
WORKER = {"slurm": '"$SLURM_ARRAY_TASK_ID"', "oar": '"$((OAR_ARRAY_INDEX - 1))"'}  # OAR indices start at 1

BODY = """{extra}
set -euo pipefail
cd {repo}
export OMP_NUM_THREADS={cpus} MKL_NUM_THREADS={cpus}
{selectarena}{guard}"{python}" -m tfmfs.cluster run --exp {exp} --out "{out}" --worker {worker} --n-workers {workers}{retry}{extflag}
"""

GUARD = """status=$("{python}" -m tfmfs.cluster run --exp {dep} --out "{out}" --status{depext} 2>/dev/null)
echo "$status"
if echo "$status" | grep -qE "'(missing|error)'"; then
    echo "{dep} is not complete (missing or error results): {exp} not run" >&2
    exit 0
fi
"""


def write_script(args) -> Path:
    out = Path(args.out).absolute()
    name = args.exp + ("_ext" if args.ext else "") + (f"_{args.tag}" if args.tag else "")
    logs = out / "logs" / name
    logs.mkdir(parents=True, exist_ok=True)
    fields = dict(
        exp=args.exp, name=name, partition=args.partition, cpus=args.cpus, mem=args.mem, time=args.time, last=args.workers - 1,
        parallel=args.parallel, workers=args.workers, logs=logs, repo=ROOT, python=args.python, out=out,
        extra="\n".join(args.extra or []), worker=WORKER[args.scheduler],
        retry=" --retry-errors" if args.retry_errors else "",
        extflag=(" --ext" if args.ext else "") + (" --methods " + " ".join(args.methods) if args.methods else ""),
        resources=args.resources or f"/nodes=1/core={args.cpus}",
        selectarena=f'export SELECTARENA_REPO="{args.selectarena_repo}"\n' if args.selectarena_repo else "",
    )
    # an extension array waits for the extension results of the other experiment
    # (width_downstream --ext needs width_sweep --ext)
    fields["guard"] = GUARD.format(dep=args.require_complete, depext=" --ext" if args.ext else "", **fields) if args.require_complete else ""
    path = out / f"array_{name}.{args.scheduler}.sh"
    path.write_text((HEADER[args.scheduler] + BODY).format(**fields))
    path.chmod(0o755)
    print(path)
    return path


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="python -m tfmfs.cluster script")
    parser.add_argument("exp", choices=EXPERIMENTS)
    parser.add_argument("--scheduler", choices=["slurm", "oar"], default="slurm")
    parser.add_argument("--out", default=str(RUNS))
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument("--selectarena-repo", help="exported as SELECTARENA_REPO in the job")
    parser.add_argument("--workers", type=int, default=100)
    parser.add_argument("--parallel", type=int, default=100, help="SLURM: max array tasks at once")
    parser.add_argument("--partition", default="cpu", help="SLURM only")
    parser.add_argument("--cpus", type=int, default=8)
    parser.add_argument("--mem", default="32G", help="SLURM only")
    parser.add_argument("--time", default="12:00:00")
    parser.add_argument("--require-complete", choices=EXPERIMENTS, help="run only if this experiment is complete")
    parser.add_argument("--retry-errors", action="store_true")
    parser.add_argument("--ext", action="store_true", help="array over the extension list (PACE / Kumo)")
    parser.add_argument("--methods", nargs="+", help="only these methods' jobs (passed to run)")
    parser.add_argument("--tag", default="", help="suffix of the script / log / job name, e.g. kumo")
    parser.add_argument("--resources", help="OAR -l resources (default /nodes=1/core=CPUS)")
    parser.add_argument("--extra", nargs="*", help="extra lines, e.g. '#SBATCH --account=x' or '. /nfs/opt/env/env.sh'")
    write_script(parser.parse_args(argv))
