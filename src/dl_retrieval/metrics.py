"""Page-ranking metrics chosen independently of scoring and training."""

from collections.abc import Callable, Mapping
from dataclasses import dataclass


@dataclass(frozen=True)
class RankingMetric:
    cutoff: int
    score: Callable[[tuple[str, ...], frozenset[str]], float]

    def __post_init__(self) -> None:
        if self.cutoff < 1:
            raise ValueError("A metric requires a positive ranking cutoff")


def _reciprocal_rank(pages: tuple[str, ...], targets: frozenset[str]) -> float:
    return next((1 / rank for rank, page in enumerate(pages, 1) if page in targets), 0.0)


def _hit(pages: tuple[str, ...], targets: frozenset[str]) -> float:
    return float(not targets.isdisjoint(pages))


def _recall(pages: tuple[str, ...], targets: frozenset[str]) -> float:
    return len(targets.intersection(pages)) / len(targets)


DEFAULT_METRICS = {
    "MRR@10": RankingMetric(10, _reciprocal_rank),
    "Hit@5": RankingMetric(5, _hit),
    "Recall@5": RankingMetric(5, _recall),
    "Recall@10": RankingMetric(10, _recall),
}


def select_metrics(
    primary: str, secondary: list[str], registry: Mapping[str, RankingMetric] = DEFAULT_METRICS,
) -> dict[str, RankingMetric]:
    """Resolve the configured primary and secondary metrics in reporting order."""
    names = [primary, *secondary]
    if len(set(names)) != len(names):
        raise ValueError("Primary and secondary metrics must be distinct")
    unknown = set(names) - registry.keys()
    if unknown:
        raise ValueError(f"Unknown ranking metrics: {', '.join(sorted(unknown))}")
    return {name: registry[name] for name in names}
