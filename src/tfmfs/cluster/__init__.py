"""Cluster experiments: job definitions, the frozen job lists, a resumable worker, and SLURM / OAR array scripts.

    python -m tfmfs.cluster run --exp s2a --status            # see runner.py
    python -m tfmfs.cluster script s2a --scheduler oar ...   # see scripts.py
    python -m tfmfs.cluster lists                            # rebuild the job lists (frozen; see scripts.py)
    python -m tfmfs.cluster check-reproduction               # see reproduction.py

How to run them on a cluster, step by step: README.md in this package.
"""
