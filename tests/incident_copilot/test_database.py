import os
import subprocess
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from functools import partial
from pathlib import Path
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr
from sqlalchemy import create_engine, delete, event, func, make_url, select, text
from sqlalchemy.orm import Session

from incident_copilot.application.search_registry import SearchRegistry
from incident_copilot.config import Settings
from incident_copilot.domain.exceptions import SearchUnavailable, StorageUnavailable
from incident_copilot.domain.search import IndexSearchResult, SearchPage
from incident_copilot.infrastructure.database.history import SqlHistoryRepository
from incident_copilot.infrastructure.database.metrics import SqlMetricsRepository
from incident_copilot.infrastructure.database.models import (
    Base,
    SearchHistory,
    SearchMetric,
    User,
)
from incident_copilot.infrastructure.search_configuration import (
    load_search_configuration,
)
from incident_copilot.infrastructure.search_records import SearchRecords
from incident_copilot.main import create_app
from incident_copilot.presentation.dependencies import get_db_session
from incident_copilot.runtime import database_resources

TEST_DATABASE = "incident_copilot_test"
PASSWORD = "ExamplePassword123"
PAGE = [
    {
        "page_id": "matplotlib:normalization",
        "score": 1.5,
        "rank": 1,
        "title": "Colormap normalization",
        "url": None,
        "snippet": None,
    }
]


@pytest.fixture(scope="module")
def test_url() -> Iterator[str]:
    config = Settings(jwt_secret_key=SecretStr("a" * 40))
    url = make_url(config.database_url.get_secret_value())
    admin = create_engine(url, isolation_level="AUTOCOMMIT")
    drop = text(f"DROP DATABASE IF EXISTS {TEST_DATABASE} WITH (FORCE)")

    with admin.connect() as connection:
        connection.execute(drop)
        connection.execute(text(f"CREATE DATABASE {TEST_DATABASE}"))

    yield url.set(database=TEST_DATABASE).render_as_string(hide_password=False)

    with admin.connect() as connection:
        connection.execute(drop)
    admin.dispose()


@pytest.fixture
def db_client(test_url: str, settings: Settings) -> Iterator[TestClient]:
    engine = create_engine(test_url)
    Base.metadata.create_all(engine)
    with engine.begin() as connection:
        for table in (SearchHistory, SearchMetric, User):
            connection.execute(delete(table))
    engine.dispose()

    config = settings.model_copy(
        update={
            "database_url": SecretStr(test_url),
            "allow_development_storage": False,
        }
    )
    with TestClient(create_app(config)) as client:
        yield client


def sign_up(client: TestClient, username: str) -> tuple[str, dict[str, str]]:
    credentials = {"username": username, "password": PASSWORD}
    user = client.post("/auth/register", json=credentials).json()
    token = client.post("/auth/token", data=credentials).json()["access_token"]
    return user["id"], {"Authorization": f"Bearer {token}"}


def save_search(client: TestClient, user_id: str, query: str, domain: str) -> None:
    resources = client.app.state.resources
    with resources.session_factory() as session:
        SqlHistoryRepository(session).save(
            user_id, query, domain, 5, "bge", "1", "565cb6c", PAGE
        )
        SqlMetricsRepository(session).save("bge", domain, 100, "success")


def test_users_are_stored_in_database(db_client):
    sign_up(db_client, "raushan")

    response = db_client.post(
        "/auth/register", json={"username": "raushan", "password": PASSWORD}
    )

    assert response.status_code == 409
    assert db_client.get("/health").json()["checks"]["database"] is True


def test_history_requires_token(db_client):
    assert db_client.get("/history").status_code == 401
    assert db_client.delete("/history").status_code == 401


def test_disabled_search_keeps_catalogue_and_rejects_all_methods(db_client):
    _, headers = sign_up(db_client, "disabled-user")
    catalogue = db_client.get("/models").json()
    assert catalogue["default_pipeline"] == "hybrid"
    assert not any(p["ready"] for p in catalogue["pipelines"])
    assert db_client.get("/info").json()["pipelines"] == catalogue["pipelines"]
    assert db_client.get("/live").status_code == 200
    assert db_client.get("/health").status_code == 503
    body = {"query": "Normalize", "domain": "matplotlib"}
    for pipeline in (None, "bm25", "bge", "hybrid"):
        response = db_client.post(
            "/forward", json={**body, "pipeline_id": pipeline}, headers=headers
        )
        assert response.status_code == 503
        assert response.json() == {"detail": "search_unavailable"}
    assert db_client.get("/history", headers=headers).json() == []
    assert db_client.get("/stats").json()["errors"] == 4


def test_history_preserves_legacy_pages_without_inventing_missing_fields(db_client):
    user_id, headers = sign_up(db_client, "legacy-user")
    legacy = [
        {"rank": 1, "title": "Colormap normalization"},
        {"rank": 2, "page_id": "matplotlib:colors", "snippet": None},
    ]
    with db_client.app.state.resources.session_factory() as session:
        SqlHistoryRepository(session).save(
            user_id, "legacy", "matplotlib", 5, "bge", "1", "565cb6c", legacy
        )

    response = db_client.get("/history", headers=headers)
    assert response.status_code == 200
    assert response.json()[0]["results"] == legacy


def test_history_filter_and_pagination(db_client):
    user_id, headers = sign_up(db_client, "raushan")
    save_search(db_client, user_id, "first", "matplotlib")
    save_search(db_client, user_id, "second", "blender")
    save_search(db_client, user_id, "third", "matplotlib")

    def queries(params):
        response = db_client.get("/history", headers=headers, params=params)
        return [item["query"] for item in response.json()]

    assert queries({}) == ["third", "second", "first"]
    assert queries({"domain": "matplotlib"}) == ["third", "first"]
    assert queries({"limit": 1, "offset": 1}) == ["second"]
    assert (
        db_client.get("/history", headers=headers, params={"limit": 0}).status_code
        == 422
    )


def test_users_do_not_share_history(db_client):
    first_id, first = sign_up(db_client, "raushan")
    second_id, second = sign_up(db_client, "nikita")
    save_search(db_client, first_id, "mine", "matplotlib")
    save_search(db_client, second_id, "other", "qgis")

    history = db_client.get("/history", headers=first).json()
    assert [item["query"] for item in history] == ["mine"]
    assert history[0]["results"] == PAGE

    assert db_client.delete("/history", headers=first).json() == {"deleted": 1}
    assert db_client.get("/history", headers=first).json() == []
    assert len(db_client.get("/history", headers=second).json()) == 1
    assert db_client.get("/stats").json()["total"] == 2


def test_empty_stats(db_client):
    assert db_client.get("/stats").json() == {
        "total": 0,
        "success": 0,
        "errors": 0,
        "duration_ms": {
            "mean": None,
            "p50": None,
            "p90": None,
            "p95": None,
            "p99": None,
        },
    }


def test_stats_on_known_values(db_client):
    with db_client.app.state.resources.session_factory() as session:
        metrics = SqlMetricsRepository(session)
        for duration in range(100, 1100, 100):
            metrics.save("bge", "matplotlib", duration, "success")
        metrics.save("bge", "matplotlib", 9000, "error")

    stats = db_client.get("/stats").json()

    assert (stats["total"], stats["success"], stats["errors"]) == (11, 10, 1)
    assert stats["duration_ms"] == pytest.approx(
        {"mean": 550, "p50": 550, "p90": 910, "p95": 955, "p99": 991}
    )


def test_development_storage_has_no_history(client):
    _, headers = sign_up(client, "raushan")

    assert client.get("/history", headers=headers).status_code == 503
    assert client.get("/stats").status_code == 503


def test_database_unavailable(settings):
    config = settings.model_copy(
        update={
            "database_url": SecretStr(
                "postgresql+psycopg://user:password@127.0.0.1:1/missing"
            )
        }
    )
    with TestClient(create_app(config, database_resources)) as client:
        assert client.get("/live").status_code == 200
        assert client.get("/health").json()["checks"]["database"] is False
        assert client.get("/stats").status_code == 503


@pytest.fixture
def migrated_settings(settings: Settings) -> Iterator[Settings]:
    database_url = os.environ.get("DATABASE_URL")
    if not database_url:
        pytest.skip("Set DATABASE_URL to a disposable PostgreSQL instance")
    admin_url = make_url(database_url)
    name = f"cp4_forward_{uuid4().hex}"
    url = admin_url.set(database=name).render_as_string(hide_password=False)
    admin = create_engine(admin_url, isolation_level="AUTOCOMMIT")
    try:
        with admin.connect() as connection:
            connection.execute(text(f"CREATE DATABASE {name}"))
        try:
            for arguments in (["upgrade", "head"], ["check"]):
                subprocess.run(
                    [sys.executable, "-m", "alembic", *arguments],
                    cwd=Path(__file__).resolve().parents[2],
                    env={**os.environ, "DATABASE_URL": url},
                    check=True,
                )
            yield settings.model_copy(
                update={
                    "database_url": SecretStr(url),
                    "allow_development_storage": False,
                }
            )
        finally:
            with admin.connect() as connection:
                connection.execute(text(f"DROP DATABASE {name}"))
    finally:
        admin.dispose()


class FixtureSearcher:
    def search(self, query: str, domain: str, top_k: int) -> IndexSearchResult:
        if query == "Unavailable":
            raise SearchUnavailable("Index temporarily unavailable")
        if query == "No matches":
            return IndexSearchResult("fixture-snapshot", ())
        page = SearchPage(
            page_id=f"{domain}:normalization",
            rank=1,
            score=1.5,
            title="Normalization",
            url="https://docs.example.test/normalization",
            snippet="Normalize values before applying a colormap.",
        )
        return IndexSearchResult("fixture-snapshot", (page,))


@pytest.fixture
def forward_client(migrated_settings: Settings) -> Iterator[TestClient]:
    @contextmanager
    def search_factory() -> Iterator[SearchRegistry]:
        configuration = load_search_configuration()
        domains = configuration.pipelines[0].domains
        yield SearchRegistry(
            configuration,
            {("bm25", domain): FixtureSearcher() for domain in domains}
            | {("bge", domain): FixtureSearcher() for domain in domains},
        )

    resources = partial(database_resources, search_factory=search_factory)
    with TestClient(create_app(migrated_settings, resources)) as client:
        yield client


@pytest.mark.parametrize("query", [" Normalize a colormap ", "No matches"])
def test_forward_saves_exact_history_and_counts_each_search_once(forward_client, query):
    client = forward_client
    assert client.get("/health").status_code == 200
    assert all(p["ready"] for p in client.get("/models").json()["pipelines"])
    _, first = sign_up(client, "first-user")
    _, second = sign_up(client, "second-user")
    body = {
        "query": query,
        "domain": "matplotlib",
        "pipeline_id": "hybrid",
    }
    before = client.get("/stats").json()
    assert client.post("/forward", json=body).status_code == 401
    assert (
        client.post(
            "/forward", json={**body, "domain": "unknown"}, headers=first
        ).status_code
        == 422
    )
    assert client.get("/stats").json() == before

    response = client.post("/forward", json=body, headers=first)
    assert response.status_code == 200
    result = response.json()
    if query == "No matches":
        assert result["results"] == []
    else:
        assert result["results"][0]["score"] == pytest.approx(2 / 61)
    failed = client.post(
        "/forward", json={**body, "query": "Unavailable"}, headers=first
    )
    assert failed.status_code == 503
    assert failed.json() == {"detail": "search_unavailable"}

    history = client.get("/history", headers=first).json()
    assert len(history) == 1
    assert {key: history[0][key] for key in result} == result
    assert client.get("/history", headers=second).json() == []
    assert client.delete("/history", headers=second).json() == {"deleted": 0}
    after = client.get("/stats").json()
    assert after["total"] == before["total"] + 2
    assert after["success"] == before["success"] + 1
    assert after["errors"] == before["errors"] + 1
    assert after["duration_ms"]["mean"] >= 0
    assert client.delete("/history", headers=first).json() == {"deleted": 1}
    assert client.get("/history", headers=first).json() == []
    assert client.get("/stats").json() == after


@pytest.mark.parametrize("table", ["search_history", "search_metrics"])
def test_forward_rolls_back_both_inserts_and_accepts_next_request(
    forward_client, table
):
    client = forward_client
    _, headers = sign_up(client, "search-user")
    sessions = client.app.state.resources.session_factory
    with sessions.begin() as session:
        session.execute(
            text(f"ALTER TABLE {table} ADD CONSTRAINT reject_inserts CHECK (false)")
        )

    flushed = []

    def track_flush(session, flush_context):
        flushed.extend(type(row) for row in session.new)

    def override() -> Iterator[Session]:
        with sessions() as session:
            event.listen(session, "after_flush", track_flush)
            yield session

    client.app.dependency_overrides[get_db_session] = override
    body = {"query": "Normalize", "domain": "matplotlib"}
    response = client.post("/forward", json=body, headers=headers)

    assert response.status_code == 503
    assert response.json() == {"detail": "storage_unavailable"}
    assert flushed == ([SearchHistory] if table == "search_metrics" else [])
    with sessions.begin() as session:
        assert session.scalar(select(func.count()).select_from(SearchHistory)) == 0
        assert session.scalar(select(func.count()).select_from(SearchMetric)) == 0
        session.execute(text(f"ALTER TABLE {table} DROP CONSTRAINT reject_inserts"))

    assert client.post("/forward", json=body, headers=headers).status_code == 200
    assert len(client.get("/history", headers=headers).json()) == 1
    stats = client.get("/stats").json()
    assert (stats["total"], stats["success"], stats["errors"]) == (1, 1, 0)
    assert client.delete("/history", headers=headers).json() == {"deleted": 1}
    assert client.get("/stats").json() == stats


def test_rejected_error_metric_preserves_search_failure(forward_client):
    client = forward_client
    _, headers = sign_up(client, "search-user")
    with client.app.state.resources.session_factory.begin() as session:
        session.execute(
            text(
                "ALTER TABLE search_metrics ADD CONSTRAINT reject_errors CHECK (status != 'error')"
            )
        )

    response = client.post(
        "/forward",
        json={"query": "Unavailable", "domain": "matplotlib"},
        headers=headers,
    )
    assert response.status_code == 503
    assert response.json() == {"detail": "search_unavailable"}
    assert client.get("/history", headers=headers).json() == []
    assert client.get("/stats").json()["total"] == 0


def test_recorder_requires_shared_session():
    with Session() as first, Session() as second:
        with pytest.raises(StorageUnavailable):
            SearchRecords(SqlHistoryRepository(first), SqlMetricsRepository(second))


def test_forward_reuses_session_and_releases_read_transaction(
    forward_client, monkeypatch
):
    client = forward_client
    _, headers = sign_up(client, "search-user")
    resources = client.app.state.resources
    sessions = []
    loaded = []
    written = []

    def track_load(session, row):
        loaded.append(type(row))

    def track_writes(session, flush_context, instances):
        written.extend(type(row) for row in session.new)

    def override() -> Iterator[Session]:
        with resources.session_factory() as session:
            sessions.append(session)
            event.listen(session, "loaded_as_persistent", track_load)
            event.listen(session, "before_flush", track_writes)
            yield session

    def search(self, query, domain, top_k):
        assert len(sessions) == 1
        assert loaded == [User]
        assert not sessions[0].in_transaction()
        return original(self, query, domain, top_k)

    original = FixtureSearcher.search
    monkeypatch.setattr(FixtureSearcher, "search", search)
    client.app.dependency_overrides[get_db_session] = override

    response = client.post(
        "/forward", json={"query": "Normalize", "domain": "matplotlib"}, headers=headers
    )
    assert response.status_code == 200
    assert written == [SearchHistory, SearchMetric]
    assert client.get("/history", headers=headers).status_code == 200
    assert loaded == [User, User, SearchHistory]
    assert client.get("/stats").status_code == 200
    assert len(set(sessions)) == 3
