import re
from dataclasses import dataclass, field
from datetime import UTC, datetime
from uuid import uuid4

from incident_copilot.application.interfaces import (
    PasswordHasher,
    TokenService,
    UserRepository,
)
from incident_copilot.domain.exceptions import InvalidCredentials, InvalidInput
from incident_copilot.domain.users import Role, User

USERNAME_PATTERN = r"[a-zA-Z0-9][a-zA-Z0-9_.-]{2,63}"


@dataclass(frozen=True, slots=True)
class AuthSecurity:
    passwords: PasswordHasher
    tokens: TokenService
    dummy_hash: str = field(init=False, repr=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "dummy_hash", self.passwords.hash(str(uuid4())))


class AuthService:
    def __init__(self, users: UserRepository, security: AuthSecurity) -> None:
        self.users = users
        self.security = security

    def register(self, username: str, password: str) -> User:
        if not re.fullmatch(USERNAME_PATTERN, username):
            raise InvalidInput("Invalid username")

        if not 12 <= len(password) <= 128:
            raise InvalidInput("Password must contain 12-128 characters")

        user = User(
            id=uuid4(),
            username=username.lower(),
            password_hash=self.security.passwords.hash(password),
            role=Role.USER,
            created_at=datetime.now(UTC),
        )

        return self.users.create(user)

    def login(self, username: str, password: str) -> str:
        if (
            not re.fullmatch(USERNAME_PATTERN, username)
            or not 1 <= len(password) <= 128
        ):
            raise InvalidCredentials("Invalid credentials")

        user = self.users.get_by_username(username.lower())

        password_hash = (
            user.password_hash if user is not None else self.security.dummy_hash
        )
        valid = self.security.passwords.verify(password, password_hash)

        if user is None or not valid:
            raise InvalidCredentials("Invalid credentials")

        return self.security.tokens.create_access_token(user.id)

    def current_user(self, token: str) -> User:
        user_id = self.security.tokens.decode_access_token(token)
        user = self.users.get_by_id(user_id)

        if user is None:
            raise InvalidCredentials("Invalid credentials")

        return user
