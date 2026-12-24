from collections.abc import Iterator
from contextlib import contextmanager

from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from incident_copilot.domain.exceptions import StorageUnavailable


@contextmanager
def transaction(session: Session) -> Iterator[None]:
    try:
        with session.begin():
            yield
    except SQLAlchemyError as exc:
        raise StorageUnavailable("Database unavailable") from exc


class SqlRepository:
    def __init__(self, session: Session) -> None:
        self.session = session

    @contextmanager
    def _session(self) -> Iterator[Session]:
        try:
            yield self.session
        except SQLAlchemyError as exc:
            self.session.rollback()
            raise StorageUnavailable("Database unavailable") from exc
