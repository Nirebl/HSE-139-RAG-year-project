from collections.abc import Iterator
from contextlib import contextmanager
from uuid import UUID

from sqlalchemy import select
from sqlalchemy.engine import Engine
from sqlalchemy.exc import IntegrityError, SQLAlchemyError
from sqlalchemy.orm import Session

from incident_copilot.domain.exceptions import DuplicateUsername, StorageUnavailable
from incident_copilot.domain.users import Role, User
from incident_copilot.infrastructure.database import models


def to_domain(row: models.User) -> User:
    return User(
        id=row.id,
        username=row.username,
        password_hash=row.password_hash,
        role=Role(row.role),
        created_at=row.created_at,
    )


class SqlUserRepository:
    def __init__(self, engine: Engine) -> None:
        self.engine = engine

    @contextmanager
    def _session(self) -> Iterator[Session]:
        try:
            with Session(self.engine) as session:
                yield session
        except SQLAlchemyError as exc:
            raise StorageUnavailable("Database unavailable") from exc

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
                raise DuplicateUsername("Username already exists") from exc
        return user

    def get_by_username(self, username: str) -> User | None:
        with self._session() as session:
            row = session.scalar(
                select(models.User).where(models.User.username == username)
            )
            return to_domain(row) if row else None

    def get_by_id(self, user_id: UUID) -> User | None:
        with self._session() as session:
            row = session.get(models.User, user_id)
            return to_domain(row) if row else None

    def ready(self) -> bool:
        try:
            with self._session() as session:
                session.execute(select(models.User.id).limit(1))
            return True
        except StorageUnavailable:
            return False
