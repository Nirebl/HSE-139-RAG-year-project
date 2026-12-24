import logging
from collections.abc import Callable, Iterator
from contextlib import AbstractContextManager, ExitStack, contextmanager
from dataclasses import dataclass

from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker

from incident_copilot.application.interfaces import (
    SearchStatus,
    UserRepository,
)
from incident_copilot.application.search_registry import SearchRegistry
from incident_copilot.config import Settings
from incident_copilot.domain.exceptions import SearchUnavailable
from incident_copilot.infrastructure.database.history import SqlHistoryRepository
from incident_copilot.infrastructure.database.metrics import SqlMetricsRepository
from incident_copilot.infrastructure.database.users import SqlUserRepository
from incident_copilot.infrastructure.dev_store import DevBase, DevUserRepository
from incident_copilot.infrastructure.retrieval.factory import configured_registry

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class Resources:
    session_factory: sessionmaker[Session]
    users: Callable[[Session], UserRepository]
    search_status: Callable[[], SearchStatus] = SearchStatus
    history: Callable[[Session], SqlHistoryRepository] | None = None
    metrics: Callable[[Session], SqlMetricsRepository] | None = None
    search_registry: SearchRegistry | None = None

    def __post_init__(self) -> None:
        if self.search_registry is not None:
            object.__setattr__(self, "search_status", self.search_registry.status)


type ResourceFactory = Callable[[Settings], AbstractContextManager[Resources]]
type SearchFactory = Callable[[], AbstractContextManager[SearchRegistry]]


@contextmanager
def development_resources(settings: Settings) -> Iterator[Resources]:
    if not settings.allow_development_storage:
        raise RuntimeError("Temporary development storage is disabled")

    engine = create_engine(
        settings.database_url.get_secret_value(),
        pool_pre_ping=True,
    )

    try:
        DevBase.metadata.create_all(engine)

        yield Resources(
            session_factory=sessionmaker(engine),
            users=DevUserRepository,
            search_registry=configured_registry(),
        )

    finally:
        engine.dispose()


@contextmanager
def database_resources(
    settings: Settings, *, search_factory: SearchFactory | None = None
) -> Iterator[Resources]:
    engine = create_engine(
        settings.database_url.get_secret_value(),
        pool_pre_ping=True,
    )

    try:
        with ExitStack() as stack:
            registry = None
            if search_factory is not None:
                try:
                    registry = stack.enter_context(search_factory())
                except SearchUnavailable:
                    logger.warning("Search resources unavailable at startup")

            if registry is None:
                registry = configured_registry()

            yield Resources(
                session_factory=sessionmaker(engine),
                users=SqlUserRepository,
                history=SqlHistoryRepository,
                metrics=SqlMetricsRepository,
                search_registry=registry,
            )

    finally:
        engine.dispose()
