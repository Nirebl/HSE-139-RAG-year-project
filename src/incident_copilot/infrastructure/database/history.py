from typing import Any
from uuid import UUID

from sqlalchemy import delete, select

from incident_copilot.infrastructure.database.base import SqlRepository, transaction
from incident_copilot.infrastructure.database.models import SearchHistory


class SqlHistoryRepository(SqlRepository):
    def save(
        self,
        user_id: UUID,
        query: str,
        domain: str,
        top_k: int,
        pipeline_id: str,
        pipeline_version: str,
        snapshot_id: str,
        results: list[dict[str, Any]],
    ) -> int:
        with transaction(self.session):
            return self.add(
                user_id,
                query,
                domain,
                top_k,
                pipeline_id,
                pipeline_version,
                snapshot_id,
                results,
            )

    def add(
        self,
        user_id: UUID,
        query: str,
        domain: str,
        top_k: int,
        pipeline_id: str,
        pipeline_version: str,
        snapshot_id: str,
        results: list[dict[str, Any]],
    ) -> int:
        row = SearchHistory(
            user_id=user_id,
            query=query,
            domain=domain,
            top_k=top_k,
            pipeline_id=pipeline_id,
            pipeline_version=pipeline_version,
            snapshot_id=snapshot_id,
            results=results,
        )
        self.session.add(row)
        self.session.flush()
        return row.id

    def get_for_user(
        self, user_id: UUID, domain: str | None, limit: int, offset: int
    ) -> list[SearchHistory]:
        statement = select(SearchHistory).where(SearchHistory.user_id == user_id)
        if domain is not None:
            statement = statement.where(SearchHistory.domain == domain)
        statement = statement.order_by(SearchHistory.id.desc())
        with self._session() as session:
            return list(session.scalars(statement.limit(limit).offset(offset)))

    def delete_for_user(self, user_id: UUID) -> int:
        statement = (
            delete(SearchHistory)
            .where(SearchHistory.user_id == user_id)
            .returning(SearchHistory.id)
        )
        with self._session() as session:
            deleted = session.scalars(statement).all()
            session.commit()
            return len(deleted)
