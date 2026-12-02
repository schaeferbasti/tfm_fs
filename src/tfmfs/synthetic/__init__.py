"""Synthetic tables with known relevant features.

    tasks       from CD-PFN's own prior, at any (p, n)                  (part 1 step 1 on the model's prior; part 2)
    copula      fixed Gaussian-copula design with typed relevant set    (part 1 step 1, SelectArena sweep)
    transforms  extra irrelevant features, near-duplicates              (part 1 prior, part 2 duplicate test)
    noise       noise columns of four shapes for validity tests          (part 1 step 1, 2b)
"""

from tfmfs.synthetic.copula import ROLES, SyntheticData, dataset_seed, generate
from tfmfs.synthetic.noise import SHAPES, add_shaped_noise
from tfmfs.synthetic.tasks import Task, cdpfn_prior, sample_task
from tfmfs.synthetic.transforms import add_duplicates, add_irrelevant

__all__ = ["Task", "cdpfn_prior", "sample_task", "add_duplicates", "add_irrelevant", "ROLES", "SyntheticData",
           "dataset_seed", "generate", "SHAPES", "add_shaped_noise"]
