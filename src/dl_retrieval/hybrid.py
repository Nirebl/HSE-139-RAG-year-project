import numpy as np


def minmax_normalize(scores: np.ndarray) -> np.ndarray:
    """Normalize scores independently for each query."""
    minimum = scores.min(axis=1, keepdims=True)
    maximum = scores.max(axis=1, keepdims=True)

    span = maximum - minimum

    return np.divide(
        scores - minimum,
        span,
        out=np.zeros_like(scores, dtype=float),
        where=span != 0,
    )


def weighted_fusion(
    bm25_scores: np.ndarray,
    bge_scores: np.ndarray,
    alpha: float = 0.5,
) -> np.ndarray:
    """Combine lexical and semantic retrieval scores."""
    if not 0 <= alpha <= 1:
        raise ValueError("Alpha must be between 0 and 1")

    if bm25_scores.shape != bge_scores.shape:
        raise ValueError("Score matrices must have equal shapes")

    bm25 = minmax_normalize(bm25_scores)
    bge = minmax_normalize(bge_scores)

    return (1 - alpha) * bm25 + alpha * bge


from scipy.stats import rankdata


def scores_to_ranks(scores: np.ndarray) -> np.ndarray:
    """Convert retrieval scores to ranks for each query."""
    return rankdata(
        -scores,
        axis=1,
        method="average",
    )


def reciprocal_rank_fusion(
    bm25_scores: np.ndarray,
    bge_scores: np.ndarray,
    k: float = 60,
) -> np.ndarray:
    """Combine retrieval results using rank fusion."""
    if k <= 0:
        raise ValueError("k must be positive")

    if bm25_scores.shape != bge_scores.shape:
        raise ValueError("Score matrices must have equal shapes")

    bm25_ranks = scores_to_ranks(bm25_scores)
    bge_ranks = scores_to_ranks(bge_scores)

    return (
        1 / (k + bm25_ranks)
        + 1 / (k + bge_ranks)
    )

def weighted_rrf(
    bm25_scores: np.ndarray,
    bge_scores: np.ndarray,
    alpha: float = 0.85,
    k: float = 60,
) -> np.ndarray:
    """Combine retrieval ranks using weighted RRF."""

    if not 0 <= alpha <= 1:
        raise ValueError("Alpha must be between 0 and 1")

    if k <= 0:
        raise ValueError("k must be positive")

    if bm25_scores.shape != bge_scores.shape:
        raise ValueError("Score matrices must have equal shapes")

    bm25_ranks = scores_to_ranks(bm25_scores)
    bge_ranks = scores_to_ranks(bge_scores)

    return (
        (1 - alpha) / (k + bm25_ranks)
        + alpha / (k + bge_ranks)
    )