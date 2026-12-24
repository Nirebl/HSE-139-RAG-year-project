from dataclasses import asdict
from uuid import UUID

from incident_copilot.domain.exceptions import StorageUnavailable
from incident_copilot.domain.search import SearchResult
from incident_copilot.infrastructure.database.base import transaction
from incident_copilot.infrastructure.database.history import SqlHistoryRepository
from incident_copilot.infrastructure.database.metrics import SqlMetricsRepository


class SearchRecords:
    """Persist each search outcome in one transaction."""

    def __init__(
        self, history: SqlHistoryRepository, metrics: SqlMetricsRepository
    ) -> None:
        if history.session is not metrics.session:
            raise StorageUnavailable("Search repositories must share a session")
        self._history = history
        self._metrics = metrics

    def save_success(
        self, user_id: UUID, result: SearchResult, duration_ms: float
    ) -> None:
        with transaction(self._history.session):
            self._history.add(
                user_id=user_id,
                query=result.query,
                domain=result.domain,
                top_k=result.top_k,
                pipeline_id=result.pipeline_id,
                pipeline_version=result.pipeline_version,
                snapshot_id=result.snapshot_id,
                results=[asdict(page) for page in result.results],
            )
            self._metrics.add(
                pipeline_id=result.pipeline_id,
                domain=result.domain,
                duration_ms=duration_ms,
                status="success",
            )

    def save_error(self, pipeline_id: str, domain: str, duration_ms: float) -> None:
        self._metrics.save(
            pipeline_id=pipeline_id,
            domain=domain,
            duration_ms=duration_ms,
            status="error",
        )
