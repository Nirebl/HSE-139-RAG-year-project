import json

import pytest
from pydantic import ValidationError

from incident_copilot.application.search_configuration import SearchConfiguration
from incident_copilot.application.search_registry import SearchRegistry
from incident_copilot.domain.exceptions import InvalidInput, SearchUnavailable
from incident_copilot.domain.search import IndexSearchResult, SearchRequest
from incident_copilot.infrastructure import search_configuration
from incident_copilot.infrastructure.search_configuration import (
    SearchConfigurationError,
    load_search_configuration,
)


class StubSearcher:
    def search(self, query: str, domain: str, top_k: int) -> IndexSearchResult:
        raise AssertionError("Resolving a pipeline must not start a search")


def test_loads_bundled_configuration_outside_repository(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    load_search_configuration.cache_clear()

    config = load_search_configuration()

    assert load_search_configuration() is config
    assert config.default_pipeline == "hybrid"
    assert (config.default_top_k, config.max_top_k) == (5, 20)
    assert [(pipeline.id, pipeline.components) for pipeline in config.pipelines] == [
        ("bm25", ("bm25",)),
        ("bge", ("bge",)),
        ("hybrid", ("bm25", "bge")),
    ]
    assert all(
        pipeline.domains == ("matplotlib", "blender", "qgis")
        for pipeline in config.pipelines
    )
    fusion = config.pipelines[-1].rrf
    assert fusion is not None
    assert (fusion.k_rrf, fusion.candidate_depth) == (60, 50)


@pytest.mark.parametrize("contents", [None, "{invalid json"])
def test_reports_missing_or_invalid_configuration(monkeypatch, tmp_path, contents):
    monkeypatch.setattr(search_configuration, "files", lambda package: tmp_path)
    load_search_configuration.cache_clear()
    if contents is not None:
        (tmp_path / "search_pipelines.json").write_text(contents, encoding="utf-8")

    with pytest.raises(SearchConfigurationError, match="search_pipelines.json"):
        load_search_configuration()


@pytest.mark.parametrize(
    ("updates", "message"),
    [
        ({"default_pipeline": "unknown"}, "Unknown default pipeline"),
        ({"default_top_k": 21}, "default_top_k must not exceed max_top_k"),
        ({"default_top_k": 0}, "greater than 0"),
        ({"max_top_k": -1}, "greater than 0"),
        ({"max_top_k": 51}, "candidate_depth must cover max_top_k"),
        ({"max_top_k": True}, "valid integer"),
    ],
)
def test_rejects_invalid_defaults_and_limits(updates, message):
    config = load_search_configuration().model_dump(mode="json")
    config.update(updates)

    with pytest.raises(ValidationError, match=message):
        SearchConfiguration.model_validate_json(json.dumps(config))


@pytest.mark.parametrize(
    ("updates", "message"),
    [
        ({"id": "bm25"}, "Duplicate pipeline ID"),
        ({"components": ["bm25", "missing"]}, "'bm25' or 'bge'"),
        ({"components": ["bge", "bge"]}, "duplicate components"),
        ({"domains": ["qgis", "qgis"]}, "duplicate domains"),
        ({"rrf": None}, "RRF is required"),
        ({"components": ["bge"]}, "RRF is required"),
        ({"rrf": {"k_rrf": 0, "candidate_depth": 50}}, "greater than 0"),
    ],
)
def test_rejects_invalid_pipelines(updates, message):
    config = load_search_configuration().model_dump(mode="json")
    config["pipelines"][-1].update(updates)

    with pytest.raises(ValidationError, match=message):
        SearchConfiguration.model_validate_json(json.dumps(config))


def test_resolves_default_and_explicit_pipeline_with_dependencies():
    bm25, bge = StubSearcher(), StubSearcher()
    registry = SearchRegistry(
        load_search_configuration(),
        {("bm25", "matplotlib"): bm25, ("bge", "matplotlib"): bge},
    )

    for pipeline_id, expected_id, expected_searchers in [
        (None, "hybrid", (bm25, bge)),
        ("bm25", "bm25", (bm25,)),
        ("bge", "bge", (bge,)),
        ("hybrid", "hybrid", (bm25, bge)),
    ]:
        request = SearchRequest("normalize", "matplotlib", 5, pipeline_id)
        pipeline = registry.resolve(request)
        assert pipeline.id == expected_id
        assert pipeline.version == "1"
        assert registry.searchers_for(pipeline, request.domain) == expected_searchers


@pytest.mark.parametrize("pipeline_id", ["unknown", ""])
def test_rejects_unknown_pipeline(pipeline_id):
    registry = SearchRegistry(load_search_configuration())

    with pytest.raises(InvalidInput, match="Unknown search pipeline"):
        registry.resolve(SearchRequest("normalize", "matplotlib", 5, pipeline_id))


def test_checks_domain_against_selected_pipeline():
    config = load_search_configuration().model_dump(mode="json")
    config["pipelines"][1]["domains"] = ["qgis"]
    registry = SearchRegistry(
        SearchConfiguration.model_validate_json(json.dumps(config))
    )

    with pytest.raises(InvalidInput, match="Unsupported domain for pipeline bge"):
        registry.resolve(SearchRequest("normalize", "matplotlib", 5, "bge"))


def test_unavailable_dependency_is_specific_to_pipeline_and_domain():
    bm25 = StubSearcher()
    registry = SearchRegistry(
        load_search_configuration(),
        {("bm25", "matplotlib"): bm25, ("bge", "qgis"): StubSearcher()},
    )

    lexical = registry.resolve(SearchRequest("normalize", "matplotlib", 5, "bm25"))
    assert registry.searchers_for(lexical, "matplotlib") == (bm25,)

    for pipeline_id in ("bge", "hybrid"):
        pipeline = registry.resolve(
            SearchRequest("normalize", "matplotlib", 5, pipeline_id)
        )
        with pytest.raises(SearchUnavailable, match=rf"{pipeline_id}.*matplotlib"):
            registry.searchers_for(pipeline, "matplotlib")
