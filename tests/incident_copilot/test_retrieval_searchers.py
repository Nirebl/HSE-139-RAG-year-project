import math
from unittest.mock import Mock

import numpy as np
import pytest

from incident_copilot.domain.exceptions import InvalidInput, SearchUnavailable
from incident_copilot.infrastructure.retrieval.bge import ROOT
from incident_copilot.infrastructure.retrieval.corpus import Chunk, load_config
from incident_copilot.infrastructure.retrieval.searchers import (
    BGEPageSearcher,
    BM25PageSearcher,
)

SETTINGS = load_config(ROOT)["baselines"]


def chunk(page: str, index: int, text: str) -> Chunk:
    return Chunk(
        id=f"matplotlib:{page}#{index}",
        page_id=f"matplotlib:{page}",
        title=page,
        url=f"https://example.org/{page}",
        text=text,
        content=f"Original fragment {page}/{index}",
    )


CHUNKS = (
    chunk("b", 0, "bar baz"),
    chunk("a", 1, "scatter plot"),
    chunk("a", 0, "scatter plot"),
    chunk("c", 0, "line plot"),
    chunk("d", 0, "axes"),
)


def test_bm25_reuses_token_index_and_cp3_scoring() -> None:
    searcher = BM25PageSearcher("matplotlib", "cp3", CHUNKS, SETTINGS)
    result = searcher.search("  SCATTER...scatter   ", "matplotlib", 50)
    assert result == searcher.search("scatter", "matplotlib", 1)
    assert result.snapshot_id == "cp3"
    (page,) = result.pages
    assert (page.page_id, page.rank) == ("matplotlib:a", 1)
    assert page.title == "a"
    assert page.url == "https://example.org/a"
    assert page.snippet == "Original fragment a/0"
    penalty = 1.2 * (1 - 0.75 + 0.75 * 2 / (9 / 5))
    assert page.score == pytest.approx(math.log(3.5 / 2.5) * 2.2 / (1 + penalty))
    assert searcher.search("no_match", "matplotlib", 5).pages == ()
    assert searcher.search("!!", "matplotlib", 5).pages == ()


def test_bm25_common_term_uses_cp3_epsilon_floor() -> None:
    searcher = BM25PageSearcher("matplotlib", "cp3", CHUNKS, SETTINGS)
    a, c = searcher.search("plot", "matplotlib", 10).pages
    assert (a.page_id, c.page_id) == ("matplotlib:a", "matplotlib:c")
    # 'scatter' (df 2) and 'plot' (df 3) cancel each other in mean IDF.
    floor = 0.25 * 4 * math.log(4.5 / 1.5) / 6
    penalty = 1.2 * (1 - 0.75 + 0.75 * 2 / (9 / 5))
    assert a.score == c.score == pytest.approx(floor * 2.2 / (1 + penalty))


def test_bge_max_pooling_and_stable_page_order() -> None:
    matrix = np.array([[1, 0], [1, 0], [0, 1], [-1, 0], [0, 1]], dtype=np.float32)
    encode = Mock(return_value=np.array([1, 0], dtype=np.float32))
    searcher = BGEPageSearcher("matplotlib", "cp3", CHUNKS, matrix, encode)
    result = searcher.search("plot a line", "matplotlib", 3)
    assert result.snapshot_id == "cp3"
    encode.assert_called_once_with("plot a line")
    assert [(p.rank, p.page_id, p.score) for p in result.pages] == [
        (1, "matplotlib:a", 1.0),
        (2, "matplotlib:b", 1.0),
        (3, "matplotlib:d", 0.0),
    ]
    assert result.pages[0].snippet == "Original fragment a/1"


@pytest.mark.parametrize(
    ("query", "domain", "limit"),
    [("plot", "qgis", 1), ("plot", "matplotlib", 0), (" ", "matplotlib", 1)],
)
def test_invalid_request(query, domain, limit) -> None:
    searcher = BM25PageSearcher("matplotlib", "cp3", CHUNKS, SETTINGS)
    with pytest.raises(InvalidInput):
        searcher.search(query, domain, limit)


def test_invalid_corpus() -> None:
    with pytest.raises(SearchUnavailable):
        BM25PageSearcher("matplotlib", "cp3", (), SETTINGS)
    with pytest.raises(SearchUnavailable):
        BM25PageSearcher("qgis", "cp3", CHUNKS, SETTINGS)
    with pytest.raises(SearchUnavailable):
        BM25PageSearcher("matplotlib", "cp3", (chunk("a", 0, "!"),), SETTINGS)


@pytest.mark.parametrize(
    "matrix",
    [np.ones(5), np.ones((4, 2)), np.ones((5, 0)), np.full((5, 2), np.nan)],
)
def test_invalid_embedding_matrix(matrix) -> None:
    with pytest.raises(SearchUnavailable):
        BGEPageSearcher("matplotlib", "cp3", CHUNKS, matrix, lambda _: np.ones(2))


@pytest.mark.parametrize("query", [np.ones((1, 2)), np.ones(3), np.array([np.nan, 1])])
def test_invalid_query_vector(query) -> None:
    searcher = BGEPageSearcher(
        "matplotlib", "cp3", CHUNKS, np.ones((5, 2), np.float32), lambda _: query
    )
    with pytest.raises(SearchUnavailable):
        searcher.search("plot", "matplotlib", 1)
