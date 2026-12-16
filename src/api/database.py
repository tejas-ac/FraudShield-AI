"""SQLAlchemy 2.0 engine, session factory, schema initializer, and FastAPI DB dependency."""

from __future__ import annotations

from collections.abc import Generator
from pathlib import Path
from typing import Any

from sqlalchemy import Engine, create_engine, event
from sqlalchemy.engine import URL, make_url
from sqlalchemy.orm import Session, sessionmaker

from src.api.db_models import Base
from src.config import get_logger, get_settings

logger = get_logger(__name__)


def _normalize_database_url(raw_url: str, base_dir: Path) -> URL | str:
    """Normalize SQLite relative paths and PostgreSQL psycopg v3 driver dialect URLs."""
    url_str = raw_url.strip()
    if url_str.startswith("postgres://"):
        url_str = "postgresql+psycopg://" + url_str[len("postgres://") :]
    elif url_str.startswith("postgresql://"):
        url_str = "postgresql+psycopg://" + url_str[len("postgresql://") :]

    parsed = make_url(url_str)
    if parsed.get_backend_name() == "sqlite":
        db_file = parsed.database
        if db_file and db_file != ":memory:" and not db_file.startswith("file:"):
            db_path = Path(db_file)
            if not db_path.is_absolute():
                db_path = (base_dir / db_path).resolve()
                parsed = parsed.set(database=db_path.as_posix())
            db_path.parent.mkdir(parents=True, exist_ok=True)
    return parsed


def build_engine(
    database_url: str | None = None,
    *,
    base_dir: Path | None = None,
) -> Engine:
    """Create a SQLAlchemy 2.0 Engine configured for SQLite or PostgreSQL."""
    settings = get_settings()
    raw_url = database_url or settings.DATABASE_URL
    resolved_base_dir = base_dir or settings.BASE_DIR
    normalized_url = _normalize_database_url(raw_url, resolved_base_dir)

    backend = (
        normalized_url.get_backend_name()
        if isinstance(normalized_url, URL)
        else make_url(normalized_url).get_backend_name()
    )

    engine_kwargs: dict[str, Any] = {"future": True}
    if backend == "sqlite":
        engine_kwargs["connect_args"] = {"check_same_thread": False}
    else:
        engine_kwargs.update(
            {
                "pool_pre_ping": True,
                "pool_size": 5,
                "max_overflow": 10,
            }
        )

    created_engine = create_engine(normalized_url, **engine_kwargs)

    if backend == "sqlite":

        @event.listens_for(created_engine, "connect")
        def _set_sqlite_pragmas(dbapi_connection: Any, _connection_record: Any) -> None:
            cursor = dbapi_connection.cursor()
            cursor.execute("PRAGMA foreign_keys=ON")
            cursor.close()

    return created_engine


def build_session_factory(bind_engine: Engine | None = None) -> sessionmaker[Session]:
    """Build a SQLAlchemy 2.0 sessionmaker bound to the target engine."""
    return sessionmaker(
        bind=bind_engine or engine,
        autocommit=False,
        autoflush=False,
        expire_on_commit=False,
    )


engine: Engine = build_engine()
SessionLocal: sessionmaker[Session] = build_session_factory(engine)


def init_db(bind_engine: Engine | None = None) -> None:
    """Create all ORM tables and indexes if they do not exist."""
    target_engine = bind_engine or engine
    Base.metadata.create_all(bind=target_engine)
    logger.info(
        "Database schema initialized",
        extra={"dialect": target_engine.dialect.name},
    )


def get_db() -> Generator[Session, None, None]:
    """FastAPI dependency yielding a transactional SQLAlchemy Session."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
