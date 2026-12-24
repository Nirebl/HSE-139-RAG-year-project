import logging
from collections import defaultdict
from collections.abc import Iterator
from dataclasses import replace
from itertools import islice
from time import monotonic_ns
from uuid import UUID

from incident_copilot.application.interfaces import SearchRecorder
from incident_copilot.application.search_configuration import PipelineConfig, RrfConfig
from incident_copilot.application.search_registry import SearchRegistry
from incident_copilot.domain.exceptions import (
    InvalidInput,
    SearchUnavailable,
    StorageUnavailable,
)
from incident_copilot.domain.search import (
    IndexSearchResult,
    SearchPage,
    SearchRequest,
    SearchResult,
)

logger = logging.getLogger(__name__)


class SearchService:
    def __init__(self, registry: SearchRegistry) -> None:
        self._registry = registry

    def search(self, request: SearchRequest) -> SearchResult:
        return self._execute(request, self._resolve(request))

    def forward(
        self, request: SearchRequest, user_id: UUID, recorder: SearchRecorder | None
    ) -> SearchResult:
        pipeline = self._resolve(request)
        if recorder is None:
            raise StorageUnavailable("Search history and metrics are required")

        started = monotonic_ns()
        try:
            result = self._execute(request, pipeline)
        except Exception:
            duration_ms = (monotonic_ns() - started) / 1_000_000
            try:
                recorder.save_error(pipeline.id, request.domain, duration_ms)
            except Exception:
                logger.error("Could not save search error metric")
            raise

        duration_ms = (monotonic_ns() - started) / 1_000_000
        recorder.save_success(user_id, result, duration_ms)
        return result

    def _resolve(self, request: SearchRequest) -> PipelineConfig:
        max_top_k = self._registry.configuration.max_top_k
        if not 1 <= request.top_k <= max_top_k:
            raise InvalidInput(f"top_k must be between 1 and {max_top_k}")
        return self._registry.resolve(request)

    def _execute(
        self, request: SearchRequest, pipeline: PipelineConfig
    ) -> SearchResult:
        searchers = self._registry.searchers_for(pipeline, request.domain)
        rrf = pipeline.rrf
        if rrf is None:
            result = searchers[0].search(request.query, request.domain, request.top_k)
            unique_pages = islice(_unique_ranked_pages(result.pages), request.top_k)
            pages = tuple(
                replace(page, rank=rank)
                for rank, (_, page) in enumerate(unique_pages, start=1)
            )
            index_result = IndexSearchResult(result.snapshot_id, pages)
        else:
            candidates = tuple(
                searcher.search(request.query, request.domain, rrf.candidate_depth)
                for searcher in searchers
            )
            index_result = _fuse_rrf(candidates, rrf, request.top_k)

        return SearchResult.from_index(
            request,
            pipeline_id=pipeline.id,
            pipeline_version=pipeline.version,
            index_result=index_result,
        )


def _unique_ranked_pages(
    pages: tuple[SearchPage, ...],
) -> Iterator[tuple[int, SearchPage]]:
    """Keep the best occurrence of each page at its original list position."""
    seen: set[str] = set()
    for rank, page in enumerate(pages, start=1):
        if page.page_id not in seen:
            seen.add(page.page_id)
            yield rank, page


def _fuse_rrf(
    candidates: tuple[IndexSearchResult, ...], rrf: RrfConfig, top_k: int
) -> IndexSearchResult:
    snapshot_id = candidates[0].snapshot_id
    pages: dict[str, SearchPage] = {}
    scores: defaultdict[str, float] = defaultdict(float)
    for result in candidates:
        if result.snapshot_id != snapshot_id:
            raise SearchUnavailable("Hybrid search requires a shared corpus snapshot")
        for rank, page in _unique_ranked_pages(result.pages[: rrf.candidate_depth]):
            page_id = page.page_id
            scores[page_id] += 1 / (rrf.k_rrf + rank)
            previous = pages.get(page_id)
            if previous is None:
                pages[page_id] = page
            else:
                pages[page_id] = replace(
                    previous,
                    title=previous.title or page.title,
                    url=previous.url or page.url,
                    snippet=previous.snippet or page.snippet,
                )

    ordered_ids = sorted(scores, key=lambda page_id: (-scores[page_id], page_id))
    ranked_pages = tuple(
        replace(pages[page_id], score=scores[page_id], rank=rank)
        for rank, page_id in enumerate(ordered_ids[:top_k], start=1)
    )
    return IndexSearchResult(snapshot_id, ranked_pages)
