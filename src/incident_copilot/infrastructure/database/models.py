from datetime import datetime

from sqlalchemy import DateTime, ForeignKey, String, func
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column


class Base(DeclarativeBase):
    pass


class User(Base):
	__tablename__ = "users"
	id: Mapped[int] = mapped_column(primary_key=True)
	username: Mapped[str] = mapped_column(String(50), unique=True)
	password_hash: Mapped[str]
	role: Mapped[str] = mapped_column(String(20), server_default="USER")
	created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())

class SearchHistory(Base):
	__tablename__ = 'search_history'
	id: Mapped[int] = mapped_column(primary_key=True)
	user_id: Mapped[int] = mapped_column(ForeignKey("users.id"), index=True)
	query: Mapped[str] = mapped_column()
	domain: Mapped[str] = mapped_column()
	top_k: Mapped[int] = mapped_column()
	pipeline_id: Mapped[str] = mapped_column()
	pipeline_version: Mapped[str] = mapped_column()
	snapshot_id: Mapped[str] = mapped_column()
	results: Mapped[list[dict]] = mapped_column(JSONB)
	created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())

class SearchMetric(Base):
    __tablename__ = "search_metrics"

    id: Mapped[int] = mapped_column(primary_key=True)
    pipeline_id: Mapped[str] = mapped_column()
    domain: Mapped[str] = mapped_column()
    duration_ms: Mapped[float] = mapped_column()
    status: Mapped[str] = mapped_column()
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())

