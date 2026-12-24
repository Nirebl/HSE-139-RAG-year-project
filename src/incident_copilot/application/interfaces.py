from dataclasses import dataclass
from typing import Protocol
from uuid import UUID

from incident_copilot.domain.search import IndexSearchResult, SearchResult
from incident_copilot.domain.users import User


class UserRepository(Protocol):
    def ready(self) -> bool: ...
    def get_by_username(self, username: str) -> User | None: ...
    def get_by_id(self, user_id: UUID) -> User | None: ...
    def create(self, user: User) -> User: ...


class PasswordHasher(Protocol):
    def hash(self, password: str) -> str: ...
    def verify(self, password: str, password_hash: str) -> bool: ...


class TokenService(Protocol):
    def create_access_token(self, user_id: UUID) -> str: ...
    def decode_access_token(self, token: str) -> UUID: ...


class PageSearcher(Protocol):
    def search(self, query: str, domain: str, top_k: int) -> IndexSearchResult:
        """Return up to top_k ranked pages and the snapshot of the index used."""
        ...


class SearchRecorder(Protocol):
    def save_success(
        self, user_id: UUID, result: SearchResult, duration_ms: float
    ) -> None: ...

    def save_error(self, pipeline_id: str, domain: str, duration_ms: float) -> None: ...


@dataclass(frozen=True, slots=True)
class SearchStatus:
    domains: tuple[str, ...] = ()
    default_pipeline: str | None = None
    pipeline_ready: bool = False
    indexes_ready: bool = False
