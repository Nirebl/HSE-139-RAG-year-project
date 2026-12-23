from sqlalchemy import select
from sqlalchemy.orm import Session

from .models import SearchHistory, SearchMetric, User


def create_user(session: Session, username: str, password_hash: str) -> User:
    user = User(username=username, password_hash=password_hash)
    session.add(user)
    session.commit()
    return user


def get_user_by_username(session: Session, username: str) -> User | None:
    return session.scalar(select(User).where(User.username == username))


def get_user_by_id(session: Session, user_id: int) -> User | None:
    return session.get(User, user_id)

def save_metric(
    session: Session, pipeline_id: str, domain: str, duration_ms: float, status: str
) -> SearchMetric:
    metric = SearchMetric(
        pipeline_id=pipeline_id,
        domain=domain,
        duration_ms=duration_ms,
        status=status,
    )
    session.add(metric)
    session.commit()
    return metric
