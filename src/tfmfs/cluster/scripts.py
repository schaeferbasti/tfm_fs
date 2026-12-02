"""Job lists (``tfmfs/cluster/jobs/jobs_<exp>.jsonl``, committed) and SLURM / OAR array scripts.

    # the job lists (needs SELECTARENA_REPO for the real-data task ids and results/part0/tables/metafeatures.csv);
    # they are frozen: the pre-registered design is these files, so only rebuild them for a new experiment
    python -m tfmfs.cluster lists

    # on the cluster: an array script for one experiment, written to <out>/array_<exp>.<scheduler>.sh
    python -m tfmfs.cluster script s2a --scheduler oar --out <results dir> --python <venv>/bin/python \
        --workers 48 --cpus 8 --time 12:00:00 --selectarena-repo <SelectArena checkout> --extra ". /nfs/opt/env/env.sh"

    # an experiment that needs another one (d2a reads the s2a selections): the script first checks that the other
    # experiment has no missing or failed results and otherwise exits without work. Submit it with a dependency
    # on the running jobs of the other experiment (OAR: oarsub -a <job id> ...; SLURM: --dependency=afterany:<id>).
    python -m tfmfs.cluster script d2a --require-complete s2a ...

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


def write_lists() -> None:
    from tfmfs.cluster import experiments as E

    JOBS.mkdir(exist_ok=True)
    for exp, build in E.BUILDERS.items():
        jobs = sorted(build(), key=E.estimate, reverse=True)
        ids = [E.job_id(j) for j in jobs]
        assert len(set(ids)) == len(ids), f"duplicate job ids in {exp}"
        (JOBS / f"jobs_{exp}.jsonl").write_text("\n".join(json.dumps(j) for j in jobs) + "\n")
        total = sum(E.estimate(j) for j in jobs) / 3600
        print(f"{exp}: {len(jobs)} jobs, estimated {total:.1f} CPU-node hours (8 CPUs)")


HEADER = {
    "slurm": """#!/bin/bash
#SBATCH --job-name=tfmfs_{exp}
#SBATCH --partition={partition}
#SBATCH --cpus-per-task={cpus}
#SBATCH --mem={mem}
#SBATCH --time={time}
#SBATCH --array=0-{last}%{parallel}
#SBATCH --output={logs}/%A_%a.out
#SBATCH --error={logs}/%A_%a.err
""",
    "oar": """#!/bin/bash
#OAR -n tfmfs_{exp}
#OAR -l /nodes=1/core={cpus},walltime={time}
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
{selectarena}{guard}"{python}" -m tfmfs.cluster run --exp {exp} --out "{out}" --worker {worker} --n-workers {workers}{retry}
"""

GUARD = """status=$("{python}" -m tfmfs.cluster run --exp {dep} --out "{out}" --status 2>/dev/null)
echo "$status"
if echo "$status" | grep -qE "'(missing|error)'"; then
    echo "{dep} is not complete (missing or error results): {exp} not run" >&2
    exit 0
fi
"""


def write_script(args) -> Path:
    out = Path(args.out).absolute()
    logs = out / "logs" / args.exp
    logs.mkdir(parents=True, exist_ok=True)
    fields = dict(
        exp=args.exp, partition=args.partition, cpus=args.cpus, mem=args.mem, time=args.time, last=args.workers - 1,
        parallel=args.parallel, workers=args.workers, logs=logs, repo=ROOT, python=args.python, out=out,
        extra="\n".join(args.extra or []), worker=WORKER[args.scheduler],
        retry=" --retry-errors" if args.retry_errors else "",
        selectarena=f'export SELECTARENA_REPO="{args.selectarena_repo}"\n' if args.selectarena_repo else "",
    )
    fields["guard"] = GUARD.format(dep=args.require_complete, **fields) if args.require_complete else ""
    path = out / f"array_{args.exp}.{args.scheduler}.sh"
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
    parser.add_argument("--extra", nargs="*", help="extra lines, e.g. '#SBATCH --account=x' or '. /nfs/opt/env/env.sh'")
    write_script(parser.parse_args(argv))
