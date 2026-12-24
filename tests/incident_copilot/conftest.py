from collections.abc import Iterator

import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr

from incident_copilot.config import Settings
from incident_copilot.main import create_app


@pytest.fixture
def settings(tmp_path) -> Settings:
    return Settings(
        database_url=SecretStr(f"sqlite:///{tmp_path / 'test.sqlite3'}"),
        jwt_secret_key=SecretStr("test-secret-" + "a" * 40),
        allow_development_storage=True,
        search_enabled=False,
    )


@pytest.fixture
def client(settings: Settings) -> Iterator[TestClient]:
    with TestClient(create_app(settings)) as test_client:
        yield test_client
