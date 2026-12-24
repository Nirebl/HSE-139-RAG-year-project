from collections.abc import Iterator
from typing import Annotated, cast

from fastapi import Depends, Request
from fastapi.security import OAuth2PasswordBearer
from sqlalchemy.orm import Session

from incident_copilot.application.auth import AuthSecurity, AuthService
from incident_copilot.application.interfaces import SearchRecorder, UserRepository
from incident_copilot.domain.exceptions import PermissionDenied
from incident_copilot.domain.users import Role, User
from incident_copilot.infrastructure.database.history import SqlHistoryRepository
from incident_copilot.infrastructure.database.metrics import SqlMetricsRepository
from incident_copilot.infrastructure.search_records import SearchRecords
from incident_copilot.runtime import Resources

oauth2_scheme = OAuth2PasswordBearer(tokenUrl="/auth/token")


def get_resources(request: Request) -> Resources:
    return cast(Resources, request.app.state.resources)


def get_db_session(
    resources: Annotated[Resources, Depends(get_resources)],
) -> Iterator[Session]:
    with resources.session_factory() as session:
        yield session


def get_users(
    resources: Annotated[Resources, Depends(get_resources)],
    session: Annotated[Session, Depends(get_db_session)],
) -> UserRepository:
    return resources.users(session)


def get_auth_service(
    request: Request,
    users: Annotated[UserRepository, Depends(get_users)],
) -> AuthService:
    return AuthService(users, cast(AuthSecurity, request.app.state.auth_security))


def get_history(
    resources: Annotated[Resources, Depends(get_resources)],
    session: Annotated[Session, Depends(get_db_session)],
) -> SqlHistoryRepository | None:
    return resources.history(session) if resources.history is not None else None


def get_metrics(
    resources: Annotated[Resources, Depends(get_resources)],
    session: Annotated[Session, Depends(get_db_session)],
) -> SqlMetricsRepository | None:
    return resources.metrics(session) if resources.metrics is not None else None


def get_search_recorder(
    history: Annotated[SqlHistoryRepository | None, Depends(get_history)],
    metrics: Annotated[SqlMetricsRepository | None, Depends(get_metrics)],
) -> SearchRecorder | None:
    if history is None or metrics is None:
        return None
    return SearchRecords(history, metrics)


def get_current_user(
    token: Annotated[str, Depends(oauth2_scheme)],
    auth: Annotated[AuthService, Depends(get_auth_service)],
) -> User:
    return auth.current_user(token)


def require_admin(
    user: Annotated[User, Depends(get_current_user)],
) -> User:
    if user.role != Role.ADMIN:
        raise PermissionDenied("Administrator permissions required")

    return user
