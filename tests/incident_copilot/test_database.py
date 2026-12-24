from collections.abc import Iterator

import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr
from sqlalchemy import create_engine, delete, make_url, text

from incident_copilot.config import Settings
from incident_copilot.infrastructure.database.models import (
    Base,
    SearchHistory,
    SearchMetric,
    User,
)
from incident_copilot.main import create_app
from incident_copilot.runtime import database_resources

TEST_DATABASE = "incident_copilot_test"
PASSWORD = "ExamplePassword123"
PAGE = [{"rank": 1, "title": "Colormap normalization"}]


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
    resources.history.save(user_id, query, domain, 5, "bge", "1", "565cb6c", PAGE)
    resources.metrics.save("bge", domain, 100, "success")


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
    metrics = db_client.app.state.resources.metrics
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
        assert client.get("/health").json()["checks"]["database"] is False
        assert client.get("/stats").status_code == 503
