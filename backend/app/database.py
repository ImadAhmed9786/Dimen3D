"""SQLite database setup via SQLAlchemy."""
from __future__ import annotations

from sqlalchemy import create_engine, event
from sqlalchemy.orm import sessionmaker, declarative_base

from app.config import settings

engine = create_engine(
    settings.database_url,
    connect_args={"check_same_thread": False, "timeout": 30},
    future=True,
)


@event.listens_for(engine, "connect")
def _enable_sqlite_wal(dbapi_connection, _connection_record):
    cur = dbapi_connection.cursor()
    cur.execute("PRAGMA journal_mode=WAL")
    cur.execute("PRAGMA busy_timeout=30000")
    cur.close()
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine, future=True)
Base = declarative_base()


def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


def init_db() -> None:
    from sqlalchemy import text
    from app import models  # noqa: F401
    Base.metadata.create_all(bind=engine)
    # Safe lightweight schema migration for existing SQLite databases
    with engine.begin() as conn:
        cols = {row[1] for row in conn.execute(text("PRAGMA table_info(conversions)")).fetchall()}
        if "history_json" not in cols:
            conn.execute(text("ALTER TABLE conversions ADD COLUMN history_json TEXT"))
        exp_cols = {row[1] for row in conn.execute(text("PRAGMA table_info(exports)")).fetchall()}
        if "user_id" not in exp_cols:
            conn.execute(text("ALTER TABLE exports ADD COLUMN user_id VARCHAR(36)"))
        if "verification_status" not in exp_cols:
            conn.execute(text("ALTER TABLE exports ADD COLUMN verification_status VARCHAR(40)"))
        if "override_used" not in exp_cols:
            conn.execute(text("ALTER TABLE exports ADD COLUMN override_used BOOLEAN DEFAULT 0"))
        if "override_at" not in exp_cols:
            conn.execute(text("ALTER TABLE exports ADD COLUMN override_at DATETIME"))
        if "override_unverified_json" not in exp_cols:
            conn.execute(text("ALTER TABLE exports ADD COLUMN override_unverified_json TEXT"))
        if "traceability_json" not in exp_cols:
            conn.execute(text("ALTER TABLE exports ADD COLUMN traceability_json TEXT"))
