from datetime import datetime
from typing import Annotated

from fastapi import APIRouter, Depends, Query
from pydantic import BaseModel, ConfigDict

from incident_copilot.domain.exceptions import StorageUnavailable
from incident_copilot.domain.users import User
from incident_copilot.infrastructure.database.history import SqlHistoryRepository
from incident_copilot.presentation.dependencies import (
    get_current_user,
    get_history,
)
from incident_copilot.presentation.errors import (
    INVALID_REQUEST,
    STORAGE_UNAVAILABLE,
    UNAUTHORIZED,
)
from incident_copilot.presentation.pages import PageResponse

router = APIRouter(
    prefix="/history",
    tags=["History"],
    responses={401: UNAUTHORIZED, 503: STORAGE_UNAVAILABLE},
)


class LegacyHistoryPage(BaseModel):
    """Older JSONB rows may contain only a rank and some page metadata."""

    rank: int
    page_id: str | None = None
    score: float | None = None
    title: str | None = None
    url: str | None = None
    snippet: str | None = None


class HistoryItem(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    query: str
    domain: str
    top_k: int
    pipeline_id: str
    pipeline_version: str
    snapshot_id: str
    results: list[PageResponse | LegacyHistoryPage]
    created_at: datetime


class DeleteResponse(BaseModel):
    deleted: int


def require_history(
    history: Annotated[SqlHistoryRepository | None, Depends(get_history)],
) -> SqlHistoryRepository:
    if history is None:
        raise StorageUnavailable("History storage is not configured")
    return history


@router.get(
    "",
    summary="Read your search history",
    description=(
        "Bearer token required. Optionally filter by domain and paginate with limit and "
        "offset. Returns your searches, newest first, with their saved pages. "
        "Invalid pagination returns 422. Unavailable storage returns 503."
    ),
    responses={422: INVALID_REQUEST},
    response_model_exclude_unset=True,
)
def read_history(
    user: Annotated[User, Depends(get_current_user)],
    history: Annotated[SqlHistoryRepository, Depends(require_history)],
    domain: str | None = None,
    limit: Annotated[int, Query(ge=1, le=100)] = 20,
    offset: Annotated[int, Query(ge=0)] = 0,
) -> list[HistoryItem]:
    rows = history.get_for_user(user.id, domain, limit, offset)
    return [HistoryItem.model_validate(row) for row in rows]


@router.delete(
    "",
    summary="Delete your search history",
    description=(
        "Bearer token required. No request body. Deletes all searches of the current "
        "user and returns the number deleted. Aggregate statistics are retained. "
        "Unavailable storage returns 503."
    ),
)
def delete_history(
    user: Annotated[User, Depends(get_current_user)],
    history: Annotated[SqlHistoryRepository, Depends(require_history)],
) -> DeleteResponse:
    return DeleteResponse(deleted=history.delete_for_user(user.id))
