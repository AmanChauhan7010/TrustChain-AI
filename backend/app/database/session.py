"""SQLAlchemy database engine and session management."""

from __future__ import annotations

from collections.abc import Generator

from sqlalchemy import create_engine, event
from sqlalchemy.orm import Session, declarative_base, sessionmaker

from backend.app.core.config import get_settings

settings = get_settings()

connect_args = {"check_same_thread": False, "timeout": 15.0} if settings.DATABASE_URL.startswith("sqlite") else {}
engine = create_engine(settings.DATABASE_URL, connect_args=connect_args, future=True)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine, future=True)

# Isolated demonstration database so demo seeding/resets NEVER modify live audit history
demo_db_url = f"sqlite:///{settings.RUNTIME_DATA_DIR / 'trustchain_demo.db'}"
demo_engine = create_engine(demo_db_url, connect_args={"check_same_thread": False, "timeout": 15.0}, future=True)
DemoSessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=demo_engine, future=True)
Base = declarative_base()


def _configure_sqlite_pragmas(dbapi_connection, _connection_record) -> None:
    cursor = dbapi_connection.cursor()
    cursor.execute("PRAGMA busy_timeout=5000;")
    cursor.execute("PRAGMA journal_mode=WAL;")
    cursor.execute("PRAGMA synchronous=NORMAL;")
    cursor.execute("PRAGMA foreign_keys=ON;")
    cursor.close()


if settings.DATABASE_URL.startswith("sqlite"):
    event.listen(engine, "connect", _configure_sqlite_pragmas)
event.listen(demo_engine, "connect", _configure_sqlite_pragmas)


def get_db() -> Generator[Session, None, None]:
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


def get_demo_db() -> Generator[Session, None, None]:
    db = DemoSessionLocal()
    try:
        yield db
    finally:
        db.close()


def init_db() -> None:
    from backend.app.database import models  # noqa: F401
    Base.metadata.create_all(bind=engine)
    Base.metadata.create_all(bind=demo_engine)
