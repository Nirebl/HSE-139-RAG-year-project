from dataclasses import dataclass

from sqlalchemy import func, select

from incident_copilot.infrastructure.database.base import SqlRepository, transaction
from incident_copilot.infrastructure.database.models import SearchMetric


@dataclass(frozen=True, slots=True)
class SearchStats:
    success: int
    errors: int
    mean: float | None
    p50: float | None
    p90: float | None
    p95: float | None
    p99: float | None


class SqlMetricsRepository(SqlRepository):
    def save(
        self, pipeline_id: str, domain: str, duration_ms: float, status: str
    ) -> None:
        with transaction(self.session):
            self.add(pipeline_id, domain, duration_ms, status)

    def add(
        self, pipeline_id: str, domain: str, duration_ms: float, status: str
    ) -> None:
        self.session.add(
            SearchMetric(
                pipeline_id=pipeline_id,
                domain=domain,
                duration_ms=duration_ms,
                status=status,
            )
        )

    def get_stats(self) -> SearchStats:
        duration = SearchMetric.duration_ms
        counts = select(SearchMetric.status, func.count()).group_by(SearchMetric.status)
        durations = select(
            func.avg(duration),
            func.percentile_cont(0.5).within_group(duration),
            func.percentile_cont(0.9).within_group(duration),
            func.percentile_cont(0.95).within_group(duration),
            func.percentile_cont(0.99).within_group(duration),
        ).where(SearchMetric.status == "success")
        with self._session() as session:
            by_status = {status: count for status, count in session.execute(counts)}
            mean, p50, p90, p95, p99 = session.execute(durations).one()
        return SearchStats(
            success=by_status.get("success", 0),
            errors=by_status.get("error", 0),
            mean=mean,
            p50=p50,
            p90=p90,
            p95=p95,
            p99=p99,
        )
