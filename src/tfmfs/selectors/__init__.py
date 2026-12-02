from tfmfs.selectors.base import Selector, top_k
from tfmfs.selectors.baselines import AbsSpearman, LGBMGain, RFImportance
from tfmfs.selectors.permutation import PermutationEnsemble, permuted_scores


def get_selector(name: str, **kwargs) -> Selector:
    """By name, for command-line scripts. CD-PFN is imported lazily (it loads torch)."""
    if name.lower() in ("cdpfn", "cd-pfn"):
        from tfmfs.selectors.cdpfn import CDPFN

        return CDPFN(**kwargs)
    return {"lgbmgain": LGBMGain, "rfimportance": RFImportance, "spearman": AbsSpearman}[name.lower()](**kwargs)


__all__ = ["Selector", "top_k", "LGBMGain", "RFImportance", "AbsSpearman", "PermutationEnsemble", "permuted_scores",
           "get_selector"]
