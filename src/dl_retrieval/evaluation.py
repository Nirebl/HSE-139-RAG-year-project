"""Shared page-level evaluation for full-domain chunk scoring."""

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from statistics import mean

from .data import Chunk, Question, Snapshot
from .metrics import DEFAULT_METRICS, RankingMetric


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
    metrics_by_question: dict[str, dict[str, float]]


def _rank_pages(
    scores: Mapping[str, float], candidates: Mapping[str, Chunk], cutoff: int,
) -> tuple[str, ...]:
    if scores and scores.keys() != candidates.keys():
        raise ValueError("Chunk scores must cover exactly the question's domain corpus")
    page_scores: dict[str, float] = {}
    for chunk_id, score in scores.items():
        if not math.isfinite(score):
            raise ValueError(f"Nonfinite score for {chunk_id}")
        page = candidates[chunk_id].page_id
        page_scores[page] = max(score, page_scores.get(page, -math.inf))
    return tuple(sorted(page_scores, key=lambda page: (-page_scores[page], page))[:cutoff])


def _measure(
    question: Question, ranking: tuple[str, ...], corpus_pages: set[str],
    metrics: Mapping[str, RankingMetric],
) -> tuple[QueryMetrics, dict[str, float]]:
    targets = frozenset(question.targets)
    if not targets:
        raise ValueError(f"Unlabeled question: {question.id}")
    first = next((rank for rank, page in enumerate(ranking[:10], start=1) if page in targets), None)
    diagnostic = {
        name: metric.score(ranking[:metric.cutoff], targets)
        for name, metric in DEFAULT_METRICS.items()
    }
    if not ranking or targets.isdisjoint(corpus_pages):
        selected = dict.fromkeys(metrics, 0.0)
    else:
        selected = {
            name: diagnostic[name] if DEFAULT_METRICS.get(name) == metric
            else metric.score(ranking[:metric.cutoff], targets)
            for name, metric in metrics.items()
        }
    if any(not math.isfinite(value) for value in selected.values()):
        raise ValueError("Ranking metric returned a nonfinite value")
    return QueryMetrics(
        top_pages=ranking,
        first_relevant_rank_at_10=first,
        rr_at_10=diagnostic["MRR@10"],
        hit_at_5=diagnostic["Hit@5"],
        recall_at_5=diagnostic["Recall@5"],
        recall_at_10=diagnostic["Recall@10"],
        missing_targets=tuple(sorted(targets - corpus_pages)),
    ), selected


def evaluate(
    snapshot: Snapshot,
    question_ids: Sequence[str],
    scores_by_question: Mapping[str, Mapping[str, float]],
    *,
    metrics: Mapping[str, RankingMetric] = DEFAULT_METRICS,
) -> Evaluation:
    """Evaluate every requested ID, with an explicit empty mapping for a failed retrieval."""
    expected = set(question_ids)
    if not expected or len(expected) != len(question_ids):
        raise ValueError("Evaluation requires a nonempty sequence of unique question IDs")
    if expected != scores_by_question.keys() or not expected <= snapshot.questions.keys():
        raise ValueError("Scores must match exactly the requested snapshot question IDs")
    if not metrics:
        raise ValueError("At least one ranking metric is required")
    cutoff = max(10, *(metric.cutoff for metric in metrics.values()))
    candidates = {
        domain: {chunk.id: chunk for chunk in chunks} for domain, chunks in snapshot.chunks.items()
    }
    pages = {
        domain: {chunk.page_id for chunk in chunks} for domain, chunks in snapshot.chunks.items()
    }
    queries = {}
    metrics_by_question = {}
    for question_id in question_ids:
        question = snapshot.questions[question_id]
        try:
            ranking = _rank_pages(scores_by_question[question_id], candidates[question.domain], cutoff)
            queries[question_id], metrics_by_question[question_id] = _measure(
                question, ranking, pages[question.domain], metrics
            )
        except ValueError as error:
            raise ValueError(f"{question_id}: {error}") from error
    return Evaluation(
        metrics={
            name: mean(row[name] for row in metrics_by_question.values()) for name in metrics
        },
        queries=queries,
        metrics_by_question=metrics_by_question,
    )
