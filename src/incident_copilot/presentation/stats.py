from typing import Annotated

from fastapi import APIRouter, Depends
from pydantic import BaseModel, ConfigDict

from incident_copilot.domain.exceptions import StorageUnavailable
from incident_copilot.infrastructure.database.metrics import SqlMetricsRepository
from incident_copilot.presentation.dependencies import get_metrics
from incident_copilot.presentation.errors import STORAGE_UNAVAILABLE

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


@router.get(
    "/stats",
    summary="Read aggregate search statistics",
    description=(
        "Public. No input. Returns total, successful and failed searches across all users. "
        "Mean and p50, p90, p95 and p99 durations in milliseconds use successful searches "
        "only. Durations are null until the first success. Unavailable storage returns 503."
    ),
    responses={503: STORAGE_UNAVAILABLE},
)
def read_stats(
    metrics: Annotated[SqlMetricsRepository | None, Depends(get_metrics)],
) -> StatsResponse:
    if metrics is None:
        raise StorageUnavailable("Metrics storage is not configured")
    stats = metrics.get_stats()
    return StatsResponse(
        total=stats.success + stats.errors,
        success=stats.success,
        errors=stats.errors,
        duration_ms=DurationStats.model_validate(stats),
    )
