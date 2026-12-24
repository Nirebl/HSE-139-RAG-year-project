from uuid import UUID

from sqlalchemy import select
from sqlalchemy.exc import IntegrityError

from incident_copilot.domain.exceptions import DuplicateUsername, StorageUnavailable
from incident_copilot.domain.users import Role, User
from incident_copilot.infrastructure.database import models
from incident_copilot.infrastructure.database.base import SqlRepository


def to_domain(row: models.User) -> User:
    return User(
        id=row.id,
        username=row.username,
        password_hash=row.password_hash,
        role=Role(row.role),
        created_at=row.created_at,
    )


class SqlUserRepository(SqlRepository):
    def create(self, user: User) -> User:
        with self._session() as session:
            session.add(
                models.User(
                    id=user.id,
                    username=user.username,
                    password_hash=user.password_hash,
                    role=user.role.value,
                    created_at=user.created_at,
                )
            )
            try:
                session.commit()
            except IntegrityError as exc:
                session.rollback()
                raise DuplicateUsername("Username already exists") from exc
        return user

    def get_by_username(self, username: str) -> User | None:
        with self._session() as session, session.begin():
            row = session.scalar(
                select(models.User).where(models.User.username == username)
            )
            return to_domain(row) if row else None

    def get_by_id(self, user_id: UUID) -> User | None:
        with self._session() as session, session.begin():
            row = session.get(models.User, user_id)
            return to_domain(row) if row else None

    def ready(self) -> bool:
        try:
            with self._session() as session, session.begin():
                session.execute(select(models.User.id).limit(1))
            return True
        except StorageUnavailable:
            return False
