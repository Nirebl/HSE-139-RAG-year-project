from contextlib import contextmanager
from dataclasses import replace
from datetime import UTC, datetime
from functools import partial
from typing import Annotated
from unittest.mock import Mock
from uuid import uuid4

import pytest
from fastapi import Depends
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker

from incident_copilot.application.auth import AuthService
from incident_copilot.application.interfaces import SearchStatus
from incident_copilot.domain.exceptions import (
    DomainError,
    InvalidInput,
    StorageUnavailable,
)
from incident_copilot.domain.users import Role, User
from incident_copilot.infrastructure.dev_store import DevBase
from incident_copilot.infrastructure.security import (
    Argon2PasswordHasher,
    JWTTokenService,
)
from incident_copilot.main import create_app
from incident_copilot.presentation.dependencies import (
    get_current_user,
    get_db_session,
    require_admin,
)
from incident_copilot.runtime import development_resources

PASSWORD = "ExamplePassword123"


def register(client, username="Nursultan", password=PASSWORD):
    return client.post(
        "/auth/register",
        json={
            "username": username,
            "password": password,
        },
    )


def login(client, username="nursultan", password=PASSWORD):
    return client.post(
        "/auth/token",
        data={
            "username": username,
            "password": password,
        },
    )


def test_registration_and_login(client):
    response = register(client)

    assert response.status_code == 201

    body = response.json()

    assert set(body) == {"id", "username", "role"}
    assert body["username"] == "nursultan"
    assert body["role"] == "USER"

    response = login(client, "NURSULTAN")

    assert response.status_code == 200
    assert response.json()["token_type"] == "bearer"
    assert response.json()["access_token"]
    assert response.headers["cache-control"] == "no-store"


def test_duplicate_case_insensitive(client):
    assert register(client).status_code == 201

    response = register(client, "NURSULTAN")

    assert response.status_code == 409
    assert response.json() == {"detail": "duplicate_username"}


@pytest.mark.parametrize(
    "payload",
    [
        {},
        {"username": "ab", "password": PASSWORD},
        {"username": "nursultan", "password": "short"},
        {"username": "nursultan", "password": "a" * 129},
        {"username": "invalid name", "password": PASSWORD},
        {
            "username": "nursultan",
            "password": PASSWORD,
            "role": "ADMIN",
        },
    ],
)
def test_invalid_registration(client, payload):
    response = client.post("/auth/register", json=payload)

    assert response.status_code == 422
    assert response.json() == {"detail": "invalid_request"}


@pytest.mark.parametrize(
    "username,password",
    [
        ("nursultan", "wrong"),
        ("unknown", PASSWORD),
        ("a", PASSWORD),
        ("nursultan", "a" * 129),
    ],
)
def test_login_failure(client, username, password):
    assert register(client).status_code == 201

    response = login(client, username, password)

    assert response.status_code == 401
    assert response.headers["www-authenticate"] == "Bearer"
    assert response.json() == {"detail": "invalid_credentials"}


def test_login_missing_form(client):
    assert client.post("/auth/token", data={}).status_code == 422


def test_swagger_documents_password_flow_and_protected_operations(client):
    docs = client.get("/docs")
    assert docs.status_code == 200
    assert "SwaggerUIBundle" in docs.text
    schema = client.get("/openapi.json").json()
    components = schema["components"]
    oauth = components["securitySchemes"]["OAuth2PasswordBearer"]
    assert oauth["type"] == "oauth2"
    assert oauth["flows"]["password"]["tokenUrl"] == "/auth/token"
    paths = schema["paths"]
    assert set(paths["/auth/register"]["post"]["requestBody"]["content"]) == {
        "application/json"
    }
    form = paths["/auth/token"]["post"]["requestBody"]["content"]
    ref = form["application/x-www-form-urlencoded"]["schema"]["$ref"]
    fields = components["schemas"][ref.split("/")[-1]]
    assert set(fields["required"]) == {"username", "password"}
    protected = {("/forward", "post"), ("/history", "get"), ("/history", "delete")}
    operations = {
        (path, method): operation
        for path, methods in paths.items()
        for method, operation in methods.items()
    }
    assert len(operations) == 10
    for key, operation in operations.items():
        assert operation["summary"] and operation["description"]
        if key in protected:
            assert operation["security"] == [{"OAuth2PasswordBearer": []}]
        else:
            assert "security" not in operation


def test_protected_routes(settings):
    app = create_app(settings)

    @app.get("/test-private")
    def private(user: Annotated[User, Depends(get_current_user)]):
        return {
            "id": str(user.id),
            "role": user.role,
        }

    @app.get("/test-admin")
    def admin(user: Annotated[User, Depends(require_admin)]):
        return {"role": user.role}

    with TestClient(app) as client:
        assert client.get("/test-private").status_code == 401

        assert (
            client.get(
                "/test-private",
                headers={"Authorization": "Bearer invalid"},
            ).status_code
            == 401
        )

        registration = register(client)
        token = login(client).json()["access_token"]

        headers = {"Authorization": f"Bearer {token}"}

        private_response = client.get(
            "/test-private",
            headers=headers,
        )

        assert private_response.status_code == 200
        assert private_response.json()["id"] == registration.json()["id"]

        denied = client.get("/test-admin", headers=headers)
        assert denied.status_code == 403
        assert denied.json() == {"detail": "permission_denied"}

        unknown = JWTTokenService(settings).create_access_token(uuid4())

        assert (
            client.get(
                "/test-private",
                headers={"Authorization": f"Bearer {unknown}"},
            ).status_code
            == 401
        )

        assert (
            require_admin(
                User(
                    id=uuid4(),
                    username="admin",
                    password_hash="unused",
                    role=Role.ADMIN,
                    created_at=datetime.now(UTC),
                )
            ).role
            == Role.ADMIN
        )


@pytest.fixture
def auth(client):
    resources = client.app.state.resources
    with resources.session_factory() as session:
        yield AuthService(resources.users(session), client.app.state.auth_security)


def test_service_validation(auth):

    with pytest.raises(InvalidInput):
        auth.register("a", PASSWORD)

    with pytest.raises(InvalidInput):
        auth.register("valid", "short")


def test_live_info_and_not_ready_with_empty_search_registry(settings):
    @contextmanager
    def resources(config):
        with development_resources(config) as dev:
            yield replace(dev, search_registry=None, search_status=SearchStatus)

    with TestClient(create_app(settings, resources)) as client:
        assert client.get("/live").json() == {"status": "alive"}

        info = client.get("/info").json()
        assert info["name"] == "Incident Copilot"
        assert info["domains"] == []
        assert info["default_pipeline"] is None
        assert info["model"] is None
        assert info["pipelines"] == []
        assert client.get("/models").json() == {
            "default_pipeline": None,
            "pipelines": [],
        }

        response = client.get("/health")
        assert response.status_code == 503
        assert response.json() == {
            "status": "not_ready",
            "checks": {
                "database": True,
                "default_pipeline": False,
                "indexes": False,
            },
        }


def test_integrated_readiness_and_cleanup(settings):
    events = []

    @contextmanager
    def resources(config):
        with development_resources(config) as dev:
            events.append("started")

            try:
                yield replace(
                    dev,
                    search_registry=None,
                    search_status=lambda: SearchStatus(
                        ("matplotlib",),
                        "bge",
                        True,
                        True,
                    ),
                )
            finally:
                events.append("closed")

    with TestClient(create_app(settings, resources)) as client:
        assert client.get("/health").status_code == 200

        assert client.get("/info").json()["domains"] == ["matplotlib"]

        assert client.get("/info").json()["default_pipeline"] == "bge"

        assert events == ["started"]

    assert events == ["started", "closed"]


def test_persistence_across_restarts(settings):
    with TestClient(create_app(settings)) as client:
        assert register(client).status_code == 201

    with TestClient(create_app(settings)) as client:
        assert login(client).status_code == 200


def test_storage_unavailable(client, settings):
    engine = create_engine(settings.database_url.get_secret_value())

    try:
        DevBase.metadata.drop_all(engine)

        assert client.get("/health").json()["checks"]["database"] is False
        assert client.get("/live").status_code == 200

        assert login(client).status_code == 503
        assert register(client).status_code == 503

        unknown = JWTTokenService(settings).create_access_token(uuid4())

        response = client.get(
            "/history", headers={"Authorization": f"Bearer {unknown}"}
        )
        assert response.status_code == 503

    finally:
        engine.dispose()


def test_unknown_domain_error(settings):
    app = create_app(settings)

    @app.get("/test-error")
    def raise_error():
        raise DomainError("private error")

    with TestClient(app) as client:
        response = client.get("/test-error")

        assert response.status_code == 500

        assert response.json() == {
            "detail": "internal_error",
        }


def test_development_storage_disabled(settings):
    config = settings.model_copy(update={"allow_development_storage": False})

    with pytest.raises(
        RuntimeError,
        match="development storage is disabled",
    ):
        with TestClient(create_app(config, development_resources)):
            pass


def test_stored_credentials_and_primary_key_collision(auth):
    user = auth.register("test-user", PASSWORD)
    stored = auth.users.get_by_username("test-user")

    assert stored is not None
    assert stored.password_hash.startswith("$argon2id$")
    assert stored.password_hash != PASSWORD

    assert auth.users.get_by_id(user.id).id == user.id

    assert auth.current_user(auth.login("test-user", PASSWORD)).id == user.id

    with pytest.raises(StorageUnavailable):
        auth.users.create(replace(user, username="another-user"))


def test_session_override_uses_alternate_database_and_closes_on_error(client, tmp_path):
    closed = []

    class TrackedSession(Session):
        def close(self):
            super().close()
            closed.append(self)

    engine = create_engine(f"sqlite:///{tmp_path / 'override.sqlite3'}")
    try:
        DevBase.metadata.create_all(engine)
        resources = replace(
            client.app.state.resources,
            session_factory=sessionmaker(engine, class_=TrackedSession),
        )
        overrides = client.app.dependency_overrides
        overrides[get_db_session] = partial(get_db_session, resources)
        assert client.get("/live").status_code == 200
        assert not closed
        assert register(client).status_code == 201
        assert len(closed) == 1
        assert register(client).status_code == 409
        assert len(closed) == 2
        assert login(client).status_code == 200
        assert len(closed) == 3
        assert len(set(closed)) == 3
        assert all(not session.in_transaction() for session in closed)
        del overrides[get_db_session]
        assert login(client).status_code == 401
    finally:
        engine.dispose()


def test_dummy_hash_is_reused_for_unknown_users(settings, monkeypatch):
    hasher = Mock(wraps=Argon2PasswordHasher())
    monkeypatch.setattr("incident_copilot.main.Argon2PasswordHasher", lambda: hasher)
    with TestClient(create_app(settings)) as client:
        assert login(client, "unknown").status_code == 401
        assert login(client, "another").status_code == 401
        hasher.hash.assert_called_once()
        assert hasher.verify.call_count == 2
        assert hasher.verify.call_args_list[0] == hasher.verify.call_args_list[1]
