from datetime import UTC, datetime, timedelta
from uuid import uuid4

import jwt
import pytest
from pydantic import SecretStr, ValidationError

from incident_copilot.config import Settings
from incident_copilot.domain.exceptions import InvalidCredentials
from incident_copilot.infrastructure.security import (
    Argon2PasswordHasher,
    JWTTokenService,
)


def test_password_hash():
    hasher = Argon2PasswordHasher()
    password = "ExamplePassword123"
    hashed = hasher.hash(password)

    assert hashed.startswith("$argon2id$")
    assert hashed != password
    assert hasher.verify(password, hashed)
    assert not hasher.verify("wrong", hashed)
    assert hasher.hash(password) != hashed
    assert not hasher.verify(password, "invalid hash")


def test_settings_reject_short_secret():
    with pytest.raises(ValidationError):
        Settings(
            database_url=SecretStr("sqlite:///unused"),
            jwt_secret_key=SecretStr("short"),
        )


def test_settings_reject_invalid_expiry(settings):
    with pytest.raises(ValidationError):
        Settings(
            database_url=settings.database_url,
            jwt_secret_key=settings.jwt_secret_key,
            access_token_expire_minutes=0,
        )


def test_token_roundtrip(settings):
    tokens = JWTTokenService(settings)
    user_id = uuid4()

    token = tokens.create_access_token(user_id)

    assert tokens.decode_access_token(token) == user_id

    claims = jwt.decode(
        token,
        settings.jwt_secret_key.get_secret_value(),
        algorithms=["HS256"],
        audience=settings.jwt_audience,
        issuer=settings.jwt_issuer,
    )

    assert claims["exp"] - claims["iat"] == settings.access_token_expire_minutes * 60


@pytest.mark.parametrize(
    "change",
    [
        {"exp": 0},
        {"iss": "wrong-issuer"},
        {"aud": "wrong-audience"},
        {"token_type": "refresh"},
        {"sub": "invalid-uuid"},
        {"iat": 99999999999},
    ],
)
def test_invalid_claim(settings, change):
    tokens = JWTTokenService(settings)
    now = datetime.now(UTC)

    claims = {
        "sub": str(uuid4()),
        "iat": now,
        "exp": now + timedelta(minutes=30),
        "iss": settings.jwt_issuer,
        "aud": settings.jwt_audience,
        "token_type": "access",
    }

    claims.update(change)

    token = jwt.encode(
        claims,
        settings.jwt_secret_key.get_secret_value(),
        algorithm="HS256",
    )

    with pytest.raises(InvalidCredentials):
        tokens.decode_access_token(token)


@pytest.mark.parametrize(
    "missing",
    ["sub", "exp", "iat", "iss", "aud", "token_type"],
)
def test_missing_claim(settings, missing):
    tokens = JWTTokenService(settings)
    now = datetime.now(UTC)

    claims = {
        "sub": str(uuid4()),
        "iat": now,
        "exp": now + timedelta(minutes=30),
        "iss": settings.jwt_issuer,
        "aud": settings.jwt_audience,
        "token_type": "access",
    }

    del claims[missing]

    token = jwt.encode(
        claims,
        settings.jwt_secret_key.get_secret_value(),
        algorithm="HS256",
    )

    with pytest.raises(InvalidCredentials):
        tokens.decode_access_token(token)


def test_invalid_signature(settings):
    other = settings.model_copy(update={"jwt_secret_key": SecretStr("b" * 64)})

    token = JWTTokenService(other).create_access_token(uuid4())

    with pytest.raises(InvalidCredentials):
        JWTTokenService(settings).decode_access_token(token)


def test_malformed_token(settings):
    with pytest.raises(InvalidCredentials):
        JWTTokenService(settings).decode_access_token("not-a-jwt")
