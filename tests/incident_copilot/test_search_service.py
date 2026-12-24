from dataclasses import replace

import pytest

from incident_copilot.application.interfaces import PageSearcher
from incident_copilot.application.search import SearchService
from incident_copilot.application.search_configuration import (
    ComponentId,
    PipelineConfig,
    RrfConfig,
    SearchConfiguration,
)
from incident_copilot.application.search_registry import SearchRegistry
from incident_copilot.domain.exceptions import InvalidInput, SearchUnavailable
from incident_copilot.domain.search import IndexSearchResult, SearchPage, SearchRequest
from incident_copilot.infrastructure.search_configuration import (
    load_search_configuration,
)

DOMAIN = "matplotlib"
QUERY = "How to normalize a colormap?"
SNAPSHOT = "cp3-fixture-corpus"


def ranking(*slugs: str) -> tuple[SearchPage, ...]:
    return tuple(
        SearchPage(f"{DOMAIN}:{slug}", score=100 - rank, rank=rank)
        for rank, slug in enumerate(slugs, start=1)
    )


class StubSearcher:
    def __init__(
        self, pages: tuple[SearchPage, ...], *, snapshot_id: str = SNAPSHOT
    ) -> None:
        self.pages = pages
        self.snapshot_id = snapshot_id
        self.calls: list[tuple[str, str, int]] = []

    def search(self, query: str, domain: str, top_k: int) -> IndexSearchResult:
        self.calls.append((query, domain, top_k))
        return IndexSearchResult(self.snapshot_id, self.pages[:top_k])


class FailingSearcher:
    def __init__(self, error: Exception) -> None:
        self.error = error

    def search(self, query: str, domain: str, top_k: int) -> IndexSearchResult:
        raise self.error


def make_service(bm25: PageSearcher, bge: PageSearcher | None = None) -> SearchService:
    searchers: dict[tuple[ComponentId, str], PageSearcher] = {("bm25", DOMAIN): bm25}
    if bge is not None:
        searchers[("bge", DOMAIN)] = bge
    config = load_search_configuration().model_copy(update={"default_pipeline": "bm25"})
    return SearchService(SearchRegistry(config, searchers))


@pytest.mark.parametrize("pipeline_id", [None, "bm25", "bge"])
def test_single_pipeline_search_preserves_scores_and_calls_only_selected_component(
    pipeline_id: str | None,
) -> None:
    pages = ranking("A", "A", "B", "C")
    selected, other = StubSearcher(pages), StubSearcher(())
    if pipeline_id == "bge":
        service = make_service(other, selected)
    else:
        service = make_service(selected, other)

    result = service.search(SearchRequest(QUERY, DOMAIN, 3, pipeline_id))

    assert selected.calls == [(QUERY, DOMAIN, 3)]
    assert other.calls == []
    assert result.results == (pages[0], replace(pages[2], rank=2))
    assert (result.query, result.domain, result.top_k) == (QUERY, DOMAIN, 3)
    assert (result.pipeline_id, result.pipeline_version, result.snapshot_id) == (
        pipeline_id or "bm25",
        "1",
        SNAPSHOT,
    )


def test_hybrid_fuses_ranked_candidates_and_keeps_available_metadata() -> None:
    a, b_lexical = ranking("A", "B")
    b_semantic, c = ranking("B", "C")
    b_lexical = replace(b_lexical, title="Colormap normalization")
    b_semantic = replace(
        b_semantic,
        title="Normalization",
        url="https://docs.example.test/normalization",
        snippet="Normalize data before applying a colormap.",
    )
    bm25, bge = StubSearcher((a, b_lexical)), StubSearcher((b_semantic, c))

    result = make_service(bm25, bge).search(SearchRequest(QUERY, DOMAIN, 3, "hybrid"))

    assert bm25.calls == bge.calls == [(QUERY, DOMAIN, 50)]
    assert [page.page_id for page in result.results] == [
        b_lexical.page_id,
        a.page_id,
        c.page_id,
    ]
    assert [page.rank for page in result.results] == [1, 2, 3]
    assert [page.score for page in result.results] == pytest.approx(
        [1 / 62 + 1 / 61, 1 / 61, 1 / 62]
    )
    best = result.results[0]
    assert (best.title, best.url, best.snippet) == (
        b_lexical.title,
        b_semantic.url,
        b_semantic.snippet,
    )
    assert (result.pipeline_id, result.pipeline_version, result.snapshot_id) == (
        "hybrid",
        "1",
        SNAPSHOT,
    )


def test_hybrid_applies_top_k_after_fusion() -> None:
    bm25, bge = StubSearcher(ranking("A", "B")), StubSearcher(ranking("B", "C"))
    result = make_service(bm25, bge).search(SearchRequest(QUERY, DOMAIN, 1, "hybrid"))

    assert [(page.page_id, page.rank) for page in result.results] == [
        (f"{DOMAIN}:B", 1)
    ]


def test_hybrid_uses_configured_candidate_depth_and_rrf_constant() -> None:
    bm25, bge = StubSearcher(ranking("A", "B")), StubSearcher(ranking("B", "C"))
    pipeline = PipelineConfig(
        id="custom-hybrid",
        version="7",
        description="Test pipeline",
        domains=(DOMAIN,),
        components=("bm25", "bge"),
        rrf=RrfConfig(k_rrf=3, candidate_depth=2),
    )
    configuration = SearchConfiguration(
        default_pipeline=pipeline.id,
        default_top_k=1,
        max_top_k=2,
        pipelines=(pipeline,),
    )
    registry = SearchRegistry(
        configuration, {("bm25", DOMAIN): bm25, ("bge", DOMAIN): bge}
    )

    result = SearchService(registry).search(SearchRequest(QUERY, DOMAIN, 1))

    assert bm25.calls == bge.calls == [(QUERY, DOMAIN, 2)]
    assert result.results[0].score == pytest.approx(1 / 5 + 1 / 4)
    assert (result.pipeline_id, result.pipeline_version) == ("custom-hybrid", "7")


def test_hybrid_uses_one_contribution_per_page_per_component_at_best_rank() -> None:
    bm25, bge = StubSearcher(ranking("A", "A", "B")), StubSearcher(
        ranking("B", "C", "C")
    )
    result = make_service(bm25, bge).search(SearchRequest(QUERY, DOMAIN, 5, "hybrid"))

    assert [page.page_id for page in result.results] == [
        f"{DOMAIN}:{slug}" for slug in "BAC"
    ]
    assert [page.score for page in result.results] == pytest.approx(
        [1 / 63 + 1 / 61, 1 / 61, 1 / 62]
    )


def test_hybrid_breaks_score_ties_by_page_id() -> None:
    bm25, bge = StubSearcher(ranking("Z", "B")), StubSearcher(ranking("A", "B"))
    result = make_service(bm25, bge).search(SearchRequest(QUERY, DOMAIN, 3, "hybrid"))

    assert [page.page_id for page in result.results] == [
        f"{DOMAIN}:{slug}" for slug in "BAZ"
    ]
    assert result.results[1].score == result.results[2].score


@pytest.mark.parametrize(
    ("lexical", "semantic"), [(("A",), ()), ((), ("A",)), ((), ())]
)
def test_hybrid_accepts_empty_component_results(
    lexical: tuple[str, ...], semantic: tuple[str, ...]
) -> None:
    bm25, bge = StubSearcher(ranking(*lexical)), StubSearcher(ranking(*semantic))
    result = make_service(bm25, bge).search(SearchRequest(QUERY, DOMAIN, 3, "hybrid"))

    assert result.snapshot_id == SNAPSHOT
    assert result.results == tuple(
        replace(page, score=1 / 61) for page in ranking(*(lexical or semantic))
    )


def test_hybrid_rejects_mismatched_corpus_snapshots_even_with_an_empty_list() -> None:
    bm25, bge = StubSearcher(ranking("A")), StubSearcher(
        (), snapshot_id="other-snapshot"
    )

    with pytest.raises(SearchUnavailable, match="shared corpus snapshot"):
        make_service(bm25, bge).search(SearchRequest(QUERY, DOMAIN, 3, "hybrid"))


@pytest.mark.parametrize("error_type", [SearchUnavailable, RuntimeError])
def test_hybrid_propagates_component_errors(error_type: type[Exception]) -> None:
    error = error_type("BGE failed")
    service = make_service(StubSearcher(ranking("A")), FailingSearcher(error))

    with pytest.raises(error_type) as caught:
        service.search(SearchRequest(QUERY, DOMAIN, 3, "hybrid"))

    assert caught.value is error


def test_service_checks_all_dependencies_before_starting_hybrid_search() -> None:
    bm25 = StubSearcher(ranking("A"))

    with pytest.raises(SearchUnavailable, match="hybrid"):
        make_service(bm25).search(SearchRequest(QUERY, DOMAIN, 3, "hybrid"))

    assert bm25.calls == []


@pytest.mark.parametrize(
    "request_data",
    [
        SearchRequest(QUERY, "unknown", 3),
        SearchRequest(QUERY, DOMAIN, 3, "unknown"),
        SearchRequest(QUERY, DOMAIN, 0),
        SearchRequest(QUERY, DOMAIN, 21),
    ],
)
def test_service_rejects_invalid_requests_before_search(
    request_data: SearchRequest,
) -> None:
    bm25 = StubSearcher(ranking("A"))

    with pytest.raises(InvalidInput):
        make_service(bm25).search(request_data)

    assert bm25.calls == []
