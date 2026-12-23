from datetime import UTC, datetime, timedelta
from uuid import UUID

import jwt
from pwdlib import PasswordHash
from pwdlib.exceptions import UnknownHashError

from incident_copilot.config import Settings
from incident_copilot.domain.exceptions import InvalidCredentials


class Argon2PasswordHasher:
    def __init__(self) -> None:
        self._hasher = PasswordHash.recommended()

    def hash(self, password: str) -> str:
        return self._hasher.hash(password)

    def verify(self, password: str, password_hash: str) -> bool:
        try:
            return self._hasher.verify(password, password_hash)
        except UnknownHashError:
            return False


class JWTTokenService:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    def create_access_token(self, user_id: UUID) -> str:
        now = datetime.now(UTC)

        return jwt.encode(
            {
                "sub": str(user_id),
                "iat": now,
                "exp": now
                + timedelta(minutes=self.settings.access_token_expire_minutes),
                "iss": self.settings.jwt_issuer,
                "aud": self.settings.jwt_audience,
                "token_type": "access",
            },
            self.settings.jwt_secret_key.get_secret_value(),
            algorithm="HS256",
        )

    def decode_access_token(self, token: str) -> UUID:
        try:
            claims = jwt.decode(
                token,
                self.settings.jwt_secret_key.get_secret_value(),
                algorithms=["HS256"],
                audience=self.settings.jwt_audience,
                issuer=self.settings.jwt_issuer,
                options={
                    "require": ["sub", "iat", "exp", "iss", "aud", "token_type"],
                },
            )

            if claims["token_type"] != "access":
                raise InvalidCredentials("Invalid credentials")

            return UUID(claims["sub"])

        except (jwt.InvalidTokenError, ValueError, TypeError, AttributeError) as exc:
            raise InvalidCredentials("Invalid credentials") from exc
