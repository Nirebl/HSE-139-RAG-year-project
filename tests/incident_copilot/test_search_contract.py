import json
from dataclasses import asdict, replace

import pytest

from incident_copilot.application.interfaces import PageSearcher
from incident_copilot.domain.search import (
    IndexSearchResult,
    SearchPage,
    SearchRequest,
    SearchResult,
)

SNAPSHOT = "cp3-fixture-corpus"
QUERY = "How to normalize a colormap?"


class StubPageSearcher:
    def search(self, query: str, domain: str, top_k: int) -> IndexSearchResult:
        pages: tuple[SearchPage, ...] = ()
        if (query, domain) == (QUERY, "matplotlib"):
            pages = (
                SearchPage(
                    page_id="matplotlib:tutorials/normalization",
                    score=2,
                    rank=1,
                    title="Normalization",
                    url="https://docs.example.test/tutorials/normalization",
                    snippet="Normalize data before applying a colormap.",
                ),
                SearchPage(
                    page_id="matplotlib:api/normalization",
                    score=1.5,
                    rank=2,
                    title="Normalization",
                ),
            )
        return IndexSearchResult(SNAPSHOT, pages[:top_k])


def build_result(searcher: PageSearcher, request: SearchRequest) -> SearchResult:
    return SearchResult.from_index(
        request,
        pipeline_id="bm25",
        pipeline_version="1.0",
        index_result=searcher.search(request.query, request.domain, request.top_k),
    )


def test_ranked_pages_and_provenance_serialize_as_strict_json() -> None:
    result = build_result(
        StubPageSearcher(), SearchRequest(QUERY, "matplotlib", 2, pipeline_id="bm25")
    )

    assert type(result.results[0].score) is float
    assert json.loads(json.dumps(asdict(result), allow_nan=False)) == {
        "query": QUERY,
        "domain": "matplotlib",
        "top_k": 2,
        "pipeline_id": "bm25",
        "pipeline_version": "1.0",
        "snapshot_id": SNAPSHOT,
        "results": [
            {
                "page_id": "matplotlib:tutorials/normalization",
                "title": "Normalization",
                "url": "https://docs.example.test/tutorials/normalization",
                "snippet": "Normalize data before applying a colormap.",
                "score": 2.0,
                "rank": 1,
            },
            {
                "page_id": "matplotlib:api/normalization",
                "title": "Normalization",
                "url": None,
                "snippet": None,
                "score": 1.5,
                "rank": 2,
            },
        ],
    }


def test_empty_result_keeps_resolved_pipeline_and_snapshot() -> None:
    request = SearchRequest("Unknown term", "matplotlib", 5)
    result = build_result(StubPageSearcher(), request)
    payload = json.loads(json.dumps(asdict(result), allow_nan=False))

    assert request.pipeline_id is None
    assert payload["results"] == []
    assert payload["pipeline_id"] == "bm25"
    assert payload["pipeline_version"] == "1.0"
    assert payload["snapshot_id"] == SNAPSHOT


@pytest.mark.parametrize("score", [float("nan"), float("inf"), -float("inf")])
def test_page_rejects_nonfinite_score(score: float) -> None:
    with pytest.raises(ValueError, match="finite score"):
        SearchPage(page_id="matplotlib:page", score=score, rank=1)


def test_page_requires_stable_identity() -> None:
    with pytest.raises(ValueError, match="stable page_id"):
        SearchPage(page_id=" ", score=1.0, rank=1)


def test_result_rejects_inconsistent_ranks() -> None:
    result = build_result(StubPageSearcher(), SearchRequest(QUERY, "matplotlib", 2))

    with pytest.raises(ValueError, match="Page ranks"):
        replace(result, results=result.results[::-1])


@pytest.mark.parametrize("field", ["pipeline_id", "pipeline_version", "snapshot_id"])
def test_result_requires_provenance(field: str) -> None:
    result = build_result(StubPageSearcher(), SearchRequest(QUERY, "matplotlib", 2))

    with pytest.raises(ValueError, match="requires"):
        replace(result, **{field: " "})
