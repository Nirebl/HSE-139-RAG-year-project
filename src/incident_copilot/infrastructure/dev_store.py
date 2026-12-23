"""Temporary CP4 development adapter, not the team's final database schema."""

from datetime import datetime
from uuid import UUID

from sqlalchemy import DateTime, String, Uuid, select
from sqlalchemy.engine import Engine
from sqlalchemy.exc import IntegrityError, SQLAlchemyError
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column

from incident_copilot.domain.exceptions import DuplicateUsername, StorageUnavailable
from incident_copilot.domain.users import Role, User


class DevBase(DeclarativeBase):
    pass


class DevUser(DevBase):
    __tablename__ = "cp4_dev_users"

    id: Mapped[UUID] = mapped_column(Uuid, primary_key=True)
    username: Mapped[str] = mapped_column(String(64), unique=True, nullable=False)
    password_hash: Mapped[str] = mapped_column(String(255), nullable=False)
    role: Mapped[str] = mapped_column(String(16), nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False
    )


def to_domain(row: DevUser) -> User:
    return User(
        id=row.id,
        username=row.username,
        password_hash=row.password_hash,
        role=Role(row.role),
        created_at=row.created_at,
    )


class DevUserRepository:
    def __init__(self, engine: Engine) -> None:
        self.engine = engine

    def get_by_username(self, username: str) -> User | None:
        try:
            with Session(self.engine) as session:
                row = session.scalar(
                    select(DevUser).where(DevUser.username == username)
                )
                return to_domain(row) if row is not None else None
        except SQLAlchemyError as exc:
            raise StorageUnavailable("Database unavailable") from exc

    def get_by_id(self, user_id: UUID) -> User | None:
        try:
            with Session(self.engine) as session:
                row = session.get(DevUser, user_id)
                return to_domain(row) if row is not None else None
        except SQLAlchemyError as exc:
            raise StorageUnavailable("Database unavailable") from exc

    def create(self, user: User) -> User:
        try:
            with Session(self.engine) as session:
                session.add(
                    DevUser(
                        id=user.id,
                        username=user.username,
                        password_hash=user.password_hash,
                        role=user.role.value,
                        created_at=user.created_at,
                    )
                )
                session.commit()

        except IntegrityError as exc:
            if self.get_by_username(user.username) is not None:
                raise DuplicateUsername("Username already exists") from exc

            raise StorageUnavailable("Database unavailable") from exc

        except SQLAlchemyError as exc:
            raise StorageUnavailable("Database unavailable") from exc

        return user

    def ready(self) -> bool:
        try:
            with Session(self.engine) as session:
                session.execute(select(DevUser.id).limit(1))

            return True

        except SQLAlchemyError:
            return False
