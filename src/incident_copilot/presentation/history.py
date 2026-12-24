from datetime import datetime
from typing import Annotated, Any

from fastapi import APIRouter, Depends, Query
from pydantic import BaseModel, ConfigDict

from incident_copilot.domain.exceptions import StorageUnavailable
from incident_copilot.domain.users import User
from incident_copilot.infrastructure.database.history import SqlHistoryRepository
from incident_copilot.presentation.dependencies import (
    get_current_user,
    get_resources,
)
from incident_copilot.runtime import Resources

router = APIRouter(prefix="/history", tags=["History"])


class HistoryItem(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    query: str
    domain: str
    top_k: int
    pipeline_id: str
    pipeline_version: str
    snapshot_id: str
    results: list[dict[str, Any]]
    created_at: datetime


class DeleteResponse(BaseModel):
    deleted: int


def get_history(
    resources: Annotated[Resources, Depends(get_resources)],
) -> SqlHistoryRepository:
    if resources.history is None:
        raise StorageUnavailable("History storage is not configured")
    return resources.history


@router.get("")
def read_history(
    user: Annotated[User, Depends(get_current_user)],
    history: Annotated[SqlHistoryRepository, Depends(get_history)],
    domain: str | None = None,
    limit: Annotated[int, Query(ge=1, le=100)] = 20,
    offset: Annotated[int, Query(ge=0)] = 0,
) -> list[HistoryItem]:
    rows = history.get_for_user(user.id, domain, limit, offset)
    return [HistoryItem.model_validate(row) for row in rows]


@router.delete("")
def delete_history(
    user: Annotated[User, Depends(get_current_user)],
    history: Annotated[SqlHistoryRepository, Depends(get_history)],
) -> DeleteResponse:
    return DeleteResponse(deleted=history.delete_for_user(user.id))
