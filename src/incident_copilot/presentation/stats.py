from typing import Annotated

from fastapi import APIRouter, Depends
from pydantic import BaseModel, ConfigDict

from incident_copilot.domain.exceptions import StorageUnavailable
from incident_copilot.presentation.dependencies import get_resources
from incident_copilot.runtime import Resources

router = APIRouter(tags=["Stats"])


class DurationStats(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    mean: float | None
    p50: float | None
    p90: float | None
    p95: float | None
    p99: float | None


class StatsResponse(BaseModel):
    total: int
    success: int
    errors: int
    duration_ms: DurationStats


@router.get("/stats")
def read_stats(
    resources: Annotated[Resources, Depends(get_resources)],
) -> StatsResponse:
    if resources.metrics is None:
        raise StorageUnavailable("Metrics storage is not configured")
    stats = resources.metrics.get_stats()
    return StatsResponse(
        total=stats.success + stats.errors,
        success=stats.success,
        errors=stats.errors,
        duration_ms=DurationStats.model_validate(stats),
    )
