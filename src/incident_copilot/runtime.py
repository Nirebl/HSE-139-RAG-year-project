from collections.abc import Callable, Iterator
from contextlib import AbstractContextManager, contextmanager
from dataclasses import dataclass

from sqlalchemy import create_engine

from incident_copilot.application.interfaces import SearchStatus, UserRepository
from incident_copilot.config import Settings
from incident_copilot.infrastructure.database.history import SqlHistoryRepository
from incident_copilot.infrastructure.database.metrics import SqlMetricsRepository
from incident_copilot.infrastructure.database.users import SqlUserRepository
from incident_copilot.infrastructure.dev_store import DevBase, DevUserRepository


@dataclass(frozen=True, slots=True)
class Resources:
    users: UserRepository
    database_ready: Callable[[], bool]
    search_status: Callable[[], SearchStatus]
    history: SqlHistoryRepository | None = None
    metrics: SqlMetricsRepository | None = None


type ResourceFactory = Callable[[Settings], AbstractContextManager[Resources]]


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

        users = DevUserRepository(engine)

        yield Resources(
            users=users,
            database_ready=users.ready,
            search_status=SearchStatus,
        )

    finally:
        engine.dispose()


@contextmanager
def database_resources(settings: Settings) -> Iterator[Resources]:
    engine = create_engine(
        settings.database_url.get_secret_value(),
        pool_pre_ping=True,
    )

    try:
        users = SqlUserRepository(engine)

        yield Resources(
            users=users,
            database_ready=users.ready,
            search_status=SearchStatus,
            history=SqlHistoryRepository(engine),
            metrics=SqlMetricsRepository(engine),
        )

    finally:
        engine.dispose()
