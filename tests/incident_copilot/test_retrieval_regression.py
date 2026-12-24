"""Replay the CP3 validation queries through the real CP4 search registry."""

import hashlib
import json
import os
from collections import defaultdict
from collections.abc import Iterator
from importlib.util import find_spec
from pathlib import Path

import pytest

from dl_retrieval.data import _chunks, _questions
from incident_copilot.application.search import SearchService
from incident_copilot.application.search_registry import SearchRegistry
from incident_copilot.domain.search import SearchRequest
from incident_copilot.infrastructure.retrieval.corpus import load_chunks, load_config
from incident_copilot.infrastructure.retrieval.factory import load_search

ROOT = Path(__file__).resolve().parents[2]
CONFIG = load_config(ROOT)
DATA = ROOT / CONFIG["data_directory"]
REPORT = ROOT / "reports/checkpoint-3-dl-retrieval/validation-baselines.json"


@pytest.fixture(scope="module")
def registry() -> Iterator[SearchRegistry]:
    with load_search(ROOT) as loaded:
        yield loaded


@pytest.fixture(scope="module")
def validation():
    report = json.loads(REPORT.read_bytes())
    assert len(set(report["question_ids"])) == len(report["question_ids"]) == 53
    data = (DATA / "questions.jsonl").read_text(encoding="utf-8").encode()
    assert hashlib.sha256(data).hexdigest() == CONFIG["questions_sha256"]
    questions = _questions(data, set(CONFIG["corpora_sha256"]))
    return report, [questions[qid] for qid in report["question_ids"]]


def require_bge() -> None:
    if os.getenv("CP4_TEST_BGE") == "1":
        return
    weights = ROOT / CONFIG["baselines"]["bge"]["local_directory"]
    if not (weights / "model.safetensors").is_file() or any(
        find_spec(package) is None for package in ("torch", "transformers")
    ):
        pytest.skip("Install retrieval dependencies and CP3 BGE weights")


@pytest.mark.parametrize("domain", sorted(CONFIG["corpora_sha256"]))
def test_indexed_chunks_match_cp3(domain: str) -> None:
    expected = _chunks((DATA / f"{domain}-corpus.json.gz").read_bytes(), domain)
    actual = load_chunks(ROOT, CONFIG, domain)
    assert [(c.id, c.page_id, c.text) for c in actual] == [
        (c.id, c.page_id, c.text) for c in expected
    ]


@pytest.mark.parametrize(
    ("pipeline_id", "method"), [("bm25", "BM25"), ("bge", "BGE frozen")]
)
def test_validation_top_ten_matches_cp3(
    registry: SearchRegistry, validation, pipeline_id: str, method: str
) -> None:
    if pipeline_id == "bge":
        require_bge()

    search_service = SearchService(registry)
    report, questions = validation
    queries = report["methods"][method]["queries"]
    assert set(queries) == set(report["question_ids"])

    for question in questions:
        request = SearchRequest(question.query, question.domain, 10, pipeline_id)
        result = search_service.search(request)
        assert result.snapshot_id == report["data"]["revision"]
        assert result.pipeline_id == pipeline_id
        expected = queries[question.id]["top_pages"]
        assert [p.page_id for p in result.results] == expected, question.id


@pytest.mark.parametrize("domain", sorted(CONFIG["corpora_sha256"]))
def test_hybrid_rrf(registry: SearchRegistry, validation, domain: str) -> None:
    require_bge()
    _, questions = validation
    query = next(q.query for q in questions if q.domain == domain)
    request = SearchRequest(query, domain, 10, "hybrid")
    scores = defaultdict(float)
    for method in ("bm25", "bge"):
        pipeline = registry.resolve(SearchRequest(query, domain, 10, method))
        (source,) = registry.searchers_for(pipeline, domain)
        candidates = source.search(query, domain, 50).pages
        assert len(candidates) == len({p.page_id for p in candidates}) == 50
        for rank, page in enumerate(candidates, 1):
            assert page.rank == rank
            scores[page.page_id] += 1 / (60 + rank)
    expected = sorted(scores, key=lambda key: (-scores[key], key))[:10]
    pages = SearchService(registry).search(request).results
    assert [p.page_id for p in pages] == expected
    assert [p.score for p in pages] == pytest.approx([scores[key] for key in expected])
