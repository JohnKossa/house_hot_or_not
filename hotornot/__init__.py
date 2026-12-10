"""house_hot_or_not: pairwise house-quality ranking from front photos."""

__all__ = ["PairJudge", "PairDecision"]


def __getattr__(name):
    # Lazy so that importing the package (e.g. for make-pairs / summarize) does
    # not pull in torch and the VLM stack.
    if name in __all__:
        from . import pair_judge

        return getattr(pair_judge, name)
    raise AttributeError(name)
