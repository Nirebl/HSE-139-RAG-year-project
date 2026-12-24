from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import replace
from functools import partial
from unittest.mock import Mock, create_autospec

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from incident_copilot.application.interfaces import SearchStatus
from incident_copilot.application.search_registry import SearchRegistry
from incident_copilot.config import Settings
from incident_copilot.domain.exceptions import SearchUnavailable, StorageUnavailable
from incident_copilot.domain.search import IndexSearchResult, SearchPage
from incident_copilot.infrastructure.database.history import SqlHistoryRepository
from incident_copilot.infrastructure.database.metrics import SqlMetricsRepository
from incident_copilot.infrastructure.search_configuration import (
    load_search_configuration,
)
from incident_copilot.main import create_app
from incident_copilot.runtime import (
    Resources,
    database_resources,
    development_resources,
)

DOMAINS = ("matplotlib", "blender", "qgis")
QUERY = "How to normalize a colormap?"
BODY = {"query": QUERY, "domain": "matplotlib"}
SNAPSHOT = "cp3-fixture-corpus"


class StubSearcher:
    def __init__(self) -> None:
        self.calls: list[tuple[str, str, int]] = []
        self.error: Exception | None = None

    def search(self, query: str, domain: str, top_k: int) -> IndexSearchResult:
        self.calls.append((query, domain, top_k))
        if self.error is not None:
            raise self.error
        if query == "No matches":
            return IndexSearchResult(SNAPSHOT, ())
        return IndexSearchResult(
            SNAPSHOT,
            (
                SearchPage(
                    page_id=f"{domain}:colormap-normalization",
                    score=1.5,
                    rank=1,
                    title="Colormap normalization",
                    url="https://docs.example.test/normalization",
                ),
            ),
        )


def app_with_registry(
    settings: Settings,
    registry: SearchRegistry | None,
    *,
    missing_store: str | None = None,
) -> FastAPI:
    def mock_factory(name, repository):
        if missing_store == name:
            return None
        instance = create_autospec(repository, instance=True)

        def bind(session):
            instance.session = session
            return instance

        return Mock(side_effect=bind, return_value=instance)

    @contextmanager
    def resources(config: Settings) -> Iterator[Resources]:
        with development_resources(config) as dev:
            yield replace(
                dev,
                search_registry=registry,
                search_status=SearchStatus,
                history=mock_factory("history", SqlHistoryRepository),
                metrics=mock_factory("metrics", SqlMetricsRepository),
            )

    return create_app(settings, resources)


def authenticate(client: TestClient) -> dict[str, str]:
    credentials = {"username": "search-user", "password": "ExamplePassword123"}
    assert client.post("/auth/register", json=credentials).status_code == 201
    token = client.post("/auth/token", data=credentials)
    assert token.status_code == 200
    return {"Authorization": f"Bearer {token.json()['access_token']}"}


def assert_no_writes(client: TestClient) -> None:
    resources = client.app.state.resources
    resources.history.return_value.add.assert_not_called()
    resources.metrics.return_value.add.assert_not_called()
    resources.metrics.return_value.save.assert_not_called()


@pytest.fixture
def searchers() -> tuple[StubSearcher, StubSearcher]:
    return StubSearcher(), StubSearcher()


@pytest.fixture
def search_app(settings, searchers):
    bm25, bge = searchers
    registry = SearchRegistry(
        load_search_configuration(),
        {("bm25", domain): bm25 for domain in DOMAINS}
        | {("bge", domain): bge for domain in DOMAINS},
    )
    return app_with_registry(settings, registry)


@pytest.fixture
def search_client(search_app):
    with TestClient(search_app) as client:
        yield client


@pytest.fixture
def headers(search_client):
    return authenticate(search_client)


def test_configured_pipelines_are_visible_without_ready_indexes(client):
    response = client.get("/models")

    assert response.status_code == 200
    catalogue = response.json()
    assert (
        catalogue["default_pipeline"]
        == client.get("/info").json()["default_pipeline"]
        == "hybrid"
    )
    assert [entry["id"] for entry in catalogue["pipelines"]] == [
        "bm25",
        "bge",
        "hybrid",
    ]
    for entry in catalogue["pipelines"]:
        assert set(entry) == {"id", "version", "description", "domains", "ready"}
        assert entry["version"] == "1"
        assert entry["description"]
        assert entry["domains"] == list(DOMAINS)
        assert entry["ready"] is False
    info = client.get("/info").json()
    assert info["domains"] == list(DOMAINS)
    assert info["model"]["id"] == "BAAI/bge-small-en-v1.5"
    assert "semantic search" in info["model"]["role"]
    assert "ranked list" in info["prediction"]
    assert info["pipelines"] == catalogue["pipelines"]

    health = client.get("/health")
    assert health.status_code == 503
    assert health.json()["checks"] == {
        "database": True,
        "default_pipeline": False,
        "indexes": False,
    }
    assert client.get("/live").status_code == 200


def test_models_and_health_report_ready_search(search_client, searchers):
    assert all(
        entry["ready"] for entry in search_client.get("/models").json()["pipelines"]
    )

    response = search_client.get("/health")
    assert response.status_code == 200
    assert response.json() == {
        "status": "ready",
        "checks": {"database": True, "default_pipeline": True, "indexes": True},
    }
    assert all(not searcher.calls for searcher in searchers)


@pytest.mark.parametrize("pipeline_id", ["bm25", "bge"])
def test_forward_selects_single_method_and_serializes_exact_results(
    search_client, headers, searchers, pipeline_id
):
    response = search_client.post(
        "/forward",
        json={
            "query": f"  {QUERY}\n",
            "domain": " matplotlib ",
            "pipeline_id": pipeline_id,
        },
        headers=headers,
    )

    assert response.status_code == 200
    assert response.json() == {
        **BODY,
        "top_k": 5,
        "pipeline_id": pipeline_id,
        "pipeline_version": "1",
        "snapshot_id": SNAPSHOT,
        "results": [
            {
                "page_id": "matplotlib:colormap-normalization",
                "title": "Colormap normalization",
                "url": "https://docs.example.test/normalization",
                "snippet": None,
                "score": 1.5,
                "rank": 1,
            }
        ],
    }
    selected, other = searchers if pipeline_id == "bm25" else reversed(searchers)
    assert selected.calls == [(QUERY, "matplotlib", 5)]
    assert other.calls == []
    resources = search_client.app.state.resources
    resources.history.return_value.add.assert_called_once()
    history = resources.history.return_value.add.call_args.kwargs.copy()
    with resources.session_factory() as session:
        user = resources.users(session).get_by_username("search-user")
        assert history.pop("user_id") == user.id
    assert history == response.json()


@pytest.mark.parametrize("selection", [{}, {"pipeline_id": " hybrid ", "top_k": 1}])
def test_forward_selects_hybrid_by_default_or_explicitly(
    search_client, headers, searchers, monkeypatch, selection
):
    clock = iter([1_000_000, 3_500_000])
    monkeypatch.setattr(
        "incident_copilot.application.search.monotonic_ns", clock.__next__
    )
    response = search_client.post(
        "/forward",
        json={**BODY, **selection},
        headers=headers,
    )

    assert response.status_code == 200
    result = response.json()
    assert result["pipeline_id"] == "hybrid"
    assert result["top_k"] == selection.get("top_k", 5)
    assert result["results"][0]["score"] == pytest.approx(2 / 61)
    assert all(searcher.calls == [(QUERY, "matplotlib", 50)] for searcher in searchers)
    resources = search_client.app.state.resources
    resources.history.return_value.add.assert_called_once()
    resources.metrics.return_value.add.assert_called_once_with(
        pipeline_id="hybrid", domain="matplotlib", duration_ms=2.5, status="success"
    )


@pytest.mark.parametrize(("query_length", "top_k"), [(1, 1), (2000, 20)])
def test_forward_accepts_inclusive_limits(search_client, headers, query_length, top_k):
    query = "x" * query_length
    response = search_client.post(
        "/forward",
        json={**BODY, "query": f" {query} ", "top_k": top_k},
        headers=headers,
    )

    assert response.status_code == 200
    assert response.json()["query"] == query
    assert response.json()["top_k"] == top_k


def test_forward_empty_results_are_a_success(search_client, headers):
    response = search_client.post(
        "/forward", json={**BODY, "query": "No matches"}, headers=headers
    )

    assert response.status_code == 200
    assert response.json()["results"] == []
    assert response.json()["snapshot_id"] == SNAPSHOT
    resources = search_client.app.state.resources
    assert resources.history.return_value.add.call_args.kwargs["results"] == []
    assert resources.metrics.return_value.add.call_args.kwargs["status"] == "success"


@pytest.mark.parametrize("token", [None, "invalid"])
def test_forward_requires_valid_bearer_token(search_client, searchers, token):
    headers = {} if token is None else {"Authorization": f"Bearer {token}"}
    response = search_client.post("/forward", json=BODY, headers=headers)

    assert response.status_code == 401
    assert response.headers["www-authenticate"] == "Bearer"
    assert all(not searcher.calls for searcher in searchers)
    assert_no_writes(search_client)


@pytest.mark.parametrize(
    "payload",
    [
        {"query": QUERY},
        {"domain": "matplotlib"},
        {**BODY, "query": " \t "},
        {**BODY, "query": "x" * 2001},
        {**BODY, "query": 123},
        {**BODY, "domain": 123},
        {**BODY, "domain": " "},
        {**BODY, "pipeline_id": 123},
        {**BODY, "pipeline_id": " "},
        {**BODY, "top_k": 0},
        {**BODY, "top_k": "5"},
        {**BODY, "top_k": 5.0},
        {**BODY, "top_k": True},
        {**BODY, "top_k": None},
        {**BODY, "user_id": "another-user"},
    ],
)
def test_forward_rejects_malformed_requests(search_client, headers, searchers, payload):
    response = search_client.post("/forward", json=payload, headers=headers)

    assert response.status_code == 422
    assert response.json() == {"detail": "invalid_request"}
    assert all(not searcher.calls for searcher in searchers)
    assert_no_writes(search_client)


@pytest.mark.parametrize(
    "overrides", [{"domain": "unknown"}, {"pipeline_id": "unknown"}, {"top_k": 21}]
)
def test_forward_rejects_unknown_selection_or_excessive_limit(
    search_client, headers, searchers, overrides
):
    response = search_client.post(
        "/forward", json={**BODY, **overrides}, headers=headers
    )

    assert response.status_code == 422
    assert response.json() == {"detail": "invalid_input"}
    assert all(not searcher.calls for searcher in searchers)
    assert_no_writes(search_client)


def test_forward_requires_storage_in_development(client):
    response = client.post("/forward", json=BODY, headers=authenticate(client))

    assert response.status_code == 503
    assert response.json() == {"detail": "storage_unavailable"}


@pytest.mark.parametrize("missing_store", ["history", "metrics"])
def test_forward_requires_both_stores_before_search(settings, searchers, missing_store):
    bm25, _ = searchers
    registry = SearchRegistry(
        load_search_configuration(), {("bm25", "matplotlib"): bm25}
    )
    with TestClient(
        app_with_registry(settings, registry, missing_store=missing_store)
    ) as client:
        headers = authenticate(client)
        assert (
            client.post(
                "/forward", json={**BODY, "domain": "unknown"}, headers=headers
            ).status_code
            == 422
        )
        response = client.post("/forward", json=BODY, headers=headers)
        assert response.status_code == 503
        assert response.json() == {"detail": "storage_unavailable"}
        assert bm25.calls == []


def test_forward_records_unavailable_pipeline_as_a_search_error(settings):
    registry = SearchRegistry(load_search_configuration())
    with TestClient(app_with_registry(settings, registry)) as client:
        response = client.post("/forward", json=BODY, headers=authenticate(client))
        assert response.status_code == 503
        assert response.json() == {"detail": "search_unavailable"}
        resources = client.app.state.resources
        resources.history.return_value.add.assert_not_called()
        resources.metrics.return_value.save.assert_called_once()
        assert resources.metrics.return_value.save.call_args.kwargs["status"] == "error"


def test_forward_returns_503_with_empty_registry(settings):
    with TestClient(app_with_registry(settings, None)) as client:
        response = client.post("/forward", json=BODY, headers=authenticate(client))

    assert response.status_code == 503
    assert response.json() == {"detail": "search_unavailable"}


def test_missing_bge_requires_explicit_bm25(settings, searchers):
    bm25, _ = searchers
    registry = SearchRegistry(
        load_search_configuration(), {("bm25", domain): bm25 for domain in DOMAINS}
    )
    with TestClient(app_with_registry(settings, registry)) as client:
        assert client.get("/live").status_code == 200
        assert client.get("/health").status_code == 503
        pipelines = client.get("/info").json()["pipelines"]
        assert pipelines == client.get("/models").json()["pipelines"]
        assert {p["id"]: p["ready"] for p in pipelines} == {
            "bm25": True,
            "bge": False,
            "hybrid": False,
        }
        headers = authenticate(client)
        for body in (
            BODY,
            {**BODY, "pipeline_id": "bge"},
            {**BODY, "pipeline_id": "hybrid"},
        ):
            response = client.post("/forward", json=body, headers=headers)
            assert response.status_code == 503
            assert response.json() == {"detail": "search_unavailable"}
        assert not bm25.calls
        response = client.post(
            "/forward", json={**BODY, "pipeline_id": "bm25"}, headers=headers
        )
        assert response.status_code == 200
        assert response.json()["pipeline_id"] == "bm25"
        assert bm25.calls == [(QUERY, "matplotlib", 5)]


def test_partially_available_pipeline_can_search_a_loaded_domain(settings, searchers):
    bm25, bge = searchers
    registry = SearchRegistry(
        load_search_configuration(),
        {("bm25", domain): bm25 for domain in DOMAINS} | {("bge", "matplotlib"): bge},
    )
    with TestClient(app_with_registry(settings, registry)) as client:
        catalogue = {
            entry["id"]: entry["ready"]
            for entry in client.get("/models").json()["pipelines"]
        }
        assert catalogue == {"bm25": True, "bge": False, "hybrid": False}
        assert client.get("/health").status_code == 503
        headers = authenticate(client)
        response = client.post("/forward", json=BODY, headers=headers)
        assert response.status_code == 200
        assert response.json()["pipeline_id"] == "hybrid"
        for domain, status in [("qgis", 503), ("matplotlib", 200)]:
            response = client.post(
                "/forward",
                json={**BODY, "pipeline_id": "bge", "domain": domain},
                headers=headers,
            )
            assert response.status_code == status

    assert bm25.calls == [(QUERY, "matplotlib", 50)]
    assert bge.calls == [(QUERY, "matplotlib", 50), (QUERY, "matplotlib", 5)]


def test_forward_uses_search_limits_from_the_injected_registry(settings, searchers):
    bm25, _ = searchers
    config = load_search_configuration().model_copy(
        update={"default_pipeline": "bm25", "default_top_k": 2, "max_top_k": 3}
    )
    registry = SearchRegistry(config, {("bm25", "matplotlib"): bm25})
    with TestClient(app_with_registry(settings, registry)) as client:
        headers = authenticate(client)
        response = client.post("/forward", json=BODY, headers=headers)
        assert response.status_code == 200
        assert response.json()["top_k"] == 2
        assert (
            client.post(
                "/forward", json={**BODY, "top_k": 4}, headers=headers
            ).status_code
            == 422
        )


@pytest.mark.parametrize(
    ("error", "status", "body"),
    [
        (SearchUnavailable("Private path"), 503, '{"detail":"search_unavailable"}'),
        (RuntimeError("Private path"), 500, "Internal Server Error"),
    ],
)
def test_forward_hides_component_error_details(
    search_app, searchers, error, status, body
):
    bm25, _ = searchers
    bm25.error = error
    with TestClient(search_app, raise_server_exceptions=False) as client:
        response = client.post("/forward", json=BODY, headers=authenticate(client))
        resources = client.app.state.resources
        resources.history.return_value.add.assert_not_called()
        resources.metrics.return_value.save.assert_called_once()
        assert resources.metrics.return_value.save.call_args.kwargs["status"] == "error"

    assert response.status_code == status
    assert response.text == body


def test_failed_error_metric_preserves_original_search_error(
    search_client, headers, searchers
):
    bm25, _ = searchers
    bm25.error = SearchUnavailable("Index missing")
    resources = search_client.app.state.resources
    resources.metrics.return_value.save.side_effect = StorageUnavailable(
        "Database unavailable"
    )

    response = search_client.post("/forward", json=BODY, headers=headers)

    assert response.status_code == 503
    assert response.json() == {"detail": "search_unavailable"}
    resources.history.return_value.add.assert_not_called()
    resources.metrics.return_value.save.assert_called_once()


def test_search_routes_are_documented_with_the_correct_auth_requirements(client):
    schema = client.get("/openapi.json").json()
    assert "security" not in schema["paths"]["/models"]["get"]
    forward = schema["paths"]["/forward"]["post"]
    assert forward["security"] == [{"OAuth2PasswordBearer": []}]
    assert set(forward["responses"]) == {"200", "401", "422", "503", "500"}
    request = schema["components"]["schemas"]["ForwardRequest"]
    assert set(request["required"]) == {"query", "domain"}
    assert request["properties"]["top_k"]["type"] == "integer"


def test_openapi_documents_ranked_pages_and_legacy_history(client):
    schemas = client.get("/openapi.json").json()["components"]["schemas"]
    page = schemas["PageResponse"]
    fields = page["properties"]
    assert set(page["required"]) == {
        "page_id",
        "score",
        "rank",
        "title",
        "url",
        "snippet",
    }
    assert fields["page_id"]["type"] == "string"
    assert fields["score"]["type"] == "number"
    assert fields["rank"]["type"] == "integer"
    for field in ("title", "url", "snippet"):
        assert {item["type"] for item in fields[field]["anyOf"]} == {"string", "null"}

    forward = schemas["ForwardResponse"]["properties"]["results"]
    history = schemas["HistoryItem"]["properties"]["results"]
    assert forward["type"] == history["type"] == "array"
    assert forward["items"] == {"$ref": "#/components/schemas/PageResponse"}
    assert forward["items"] in history["items"]["anyOf"]
    assert schemas["LegacyHistoryPage"]["required"] == ["rank"]


def test_openapi_documents_error_bodies_and_system_responses(client):
    schema = client.get("/openapi.json").json()
    paths = schema["paths"]
    models = schema["components"]["schemas"]
    assert models["ErrorResponse"]["required"] == ["detail"]
    assert models["ErrorResponse"]["properties"]["detail"]["type"] == "string"
    assert "HTTPValidationError" not in models
    for path, method, codes in (
        ("/auth/register", "post", ("409", "422", "503")),
        ("/auth/token", "post", ("401", "422", "503")),
        ("/forward", "post", ("401", "422", "503")),
        ("/history", "get", ("401", "422", "503")),
        ("/history", "delete", ("401", "503")),
        ("/stats", "get", ("503",)),
    ):
        responses = paths[path][method]["responses"]
        for code in codes:
            body = responses[code]["content"]["application/json"]["schema"]
            assert body == {"$ref": "#/components/schemas/ErrorResponse"}
        if "401" in codes:
            assert "WWW-Authenticate" in responses["401"]["headers"]

    failure = paths["/forward"]["post"]["responses"]["500"]["content"]
    assert failure == {"text/plain": {"schema": {"type": "string"}}}
    assert models["LiveResponse"]["properties"]["status"]["const"] == "alive"
    assert set(models["HealthChecks"]["required"]) == {
        "database",
        "default_pipeline",
        "indexes",
    }
    health = paths["/health"]["get"]["responses"]
    assert health["200"]["content"] == health["503"]["content"]


def test_search_factory_runs_once_per_lifespan_and_releases_resources(
    settings, searchers
):
    events = []
    bm25, _ = searchers

    @contextmanager
    def search_factory():
        events.append("started")
        try:
            yield SearchRegistry(
                load_search_configuration(), {("bm25", d): bm25 for d in DOMAINS}
            )
        finally:
            events.append("closed")

    resources = partial(database_resources, search_factory=search_factory)
    with TestClient(create_app(settings, resources)) as client:
        assert client.get("/models").json()["pipelines"][0]["ready"] is True
        assert client.get("/info").json()["default_pipeline"] == "hybrid"
        assert events == ["started"]
    assert events == ["started", "closed"]


def test_startup_outage_preserves_liveness_and_catalogue(settings):
    def search_factory():
        raise SearchUnavailable("Index missing")

    resources = partial(database_resources, search_factory=search_factory)
    with TestClient(create_app(settings, resources)) as client:
        assert client.get("/live").status_code == 200
        assert client.get("/health").status_code == 503
        catalogue = client.get("/models").json()
        assert catalogue["default_pipeline"] == "hybrid"
        assert all(not entry["ready"] for entry in catalogue["pipelines"])


@pytest.mark.parametrize("raise_on_failure", [False, True])
def test_index_outage_is_visible_without_restarting_search(
    searchers, settings, raise_on_failure
):
    bm25, bge = searchers
    missing = set()

    def index_ready(component, domain):
        if raise_on_failure and (component, domain) in missing:
            raise SearchUnavailable("Index temporarily unavailable")
        return (component, domain) not in missing

    registry = SearchRegistry(
        load_search_configuration(),
        {("bm25", domain): bm25 for domain in DOMAINS}
        | {("bge", domain): bge for domain in DOMAINS},
        index_ready=index_ready,
    )
    with TestClient(app_with_registry(settings, registry)) as client:
        headers = authenticate(client)
        assert client.get("/health").status_code == 200
        missing.add(("bm25", "matplotlib"))
        health = client.get("/health")
        assert health.status_code == 503
        assert health.json()["checks"] == {
            "database": True,
            "default_pipeline": True,
            "indexes": False,
        }
        assert client.get("/live").status_code == 200
        assert [p["ready"] for p in client.get("/models").json()["pipelines"]] == [
            False,
            True,
            False,
        ]
        assert client.post("/forward", json=BODY, headers=headers).status_code == 503
        assert bm25.calls == []
        missing.clear()
        assert client.get("/health").status_code == 200
        assert client.post("/forward", json=BODY, headers=headers).status_code == 200
