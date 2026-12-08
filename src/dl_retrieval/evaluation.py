"""Shared page-level evaluation for full-domain chunk scoring."""

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from statistics import mean

from .data import Chunk, Question, Snapshot


@dataclass(frozen=True)
class QueryMetrics:
    top_pages: tuple[str, ...]
    first_relevant_rank_at_10: int | None
    rr_at_10: float
    hit_at_5: float
    recall_at_5: float
    recall_at_10: float
    missing_targets: tuple[str, ...]


@dataclass(frozen=True)
class Evaluation:
    metrics: dict[str, float]
    queries: dict[str, QueryMetrics]


def _rank_pages(scores: Mapping[str, float], candidates: Mapping[str, Chunk]) -> tuple[str, ...]:
    if scores and scores.keys() != candidates.keys():
        raise ValueError("Chunk scores must cover exactly the question's domain corpus")
    page_scores: dict[str, float] = {}
    for chunk_id, score in scores.items():
        if not math.isfinite(score):
            raise ValueError(f"Nonfinite score for {chunk_id}")
        page = candidates[chunk_id].page_id
        page_scores[page] = max(score, page_scores.get(page, -math.inf))
    return tuple(sorted(page_scores, key=lambda page: (-page_scores[page], page))[:10])


def _measure(question: Question, ranking: tuple[str, ...], corpus_pages: set[str]) -> QueryMetrics:
    targets = set(question.targets)
    if not targets:
        raise ValueError(f"Unlabeled question: {question.id}")
    first = next((rank for rank, page in enumerate(ranking, start=1) if page in targets), None)
    hits_at_5 = len(targets.intersection(ranking[:5]))
    return QueryMetrics(
        top_pages=ranking,
        first_relevant_rank_at_10=first,
        rr_at_10=0.0 if first is None else 1 / first,
        hit_at_5=float(hits_at_5 > 0),
        recall_at_5=hits_at_5 / len(targets),
        recall_at_10=len(targets.intersection(ranking)) / len(targets),
        missing_targets=tuple(sorted(targets - corpus_pages)),
    )


def evaluate(
    snapshot: Snapshot,
    question_ids: Sequence[str],
    scores_by_question: Mapping[str, Mapping[str, float]],
) -> Evaluation:
    """Evaluate every requested ID, with an explicit empty mapping for a failed retrieval."""
    expected = set(question_ids)
    if not expected or len(expected) != len(question_ids):
        raise ValueError("Evaluation requires a nonempty sequence of unique question IDs")
    if expected != scores_by_question.keys() or not expected <= snapshot.questions.keys():
        raise ValueError("Scores must match exactly the requested snapshot question IDs")
    candidates = {
        domain: {chunk.id: chunk for chunk in chunks} for domain, chunks in snapshot.chunks.items()
    }
    pages = {
        domain: {chunk.page_id for chunk in chunks} for domain, chunks in snapshot.chunks.items()
    }
    queries = {}
    for question_id in question_ids:
        question = snapshot.questions[question_id]
        try:
            ranking = _rank_pages(scores_by_question[question_id], candidates[question.domain])
            queries[question_id] = _measure(question, ranking, pages[question.domain])
        except ValueError as error:
            raise ValueError(f"{question_id}: {error}") from error
    return Evaluation(
        metrics={
            "MRR@10": mean(row.rr_at_10 for row in queries.values()),
            "Hit@5": mean(row.hit_at_5 for row in queries.values()),
            "Recall@5": mean(row.recall_at_5 for row in queries.values()),
            "Recall@10": mean(row.recall_at_10 for row in queries.values()),
        },
        queries=queries,
    )
