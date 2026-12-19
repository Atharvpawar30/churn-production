"""Database configuration and session management (PostgreSQL / Supabase with SQLite fallback)."""

import os
from pathlib import Path
from urllib.parse import quote, unquote

from dotenv import load_dotenv
from sqlalchemy import create_engine
from sqlalchemy.orm import declarative_base, sessionmaker

BASE_DIR = Path(__file__).resolve().parent
PROJECT_DIR = BASE_DIR.parent

# Load .env from project root or backend/ if present
load_dotenv(PROJECT_DIR / ".env")
load_dotenv(BASE_DIR / ".env")

DEFAULT_SQLITE_URL = f"sqlite:///{BASE_DIR / 'churn_app.db'}"
raw_db_url = os.getenv("DATABASE_URL", "").strip()


def _normalize_postgres_url(url: str) -> str:
    """Ensure postgresql:// scheme and URL-encode special chars (like '@') in password."""
    if url.startswith("postgres://"):
        url = url.replace("postgres://", "postgresql://", 1)
    if "://" in url and "@" in url:
        scheme, rest = url.split("://", 1)
        userinfo, hostinfo = rest.rsplit("@", 1)
        if ":" in userinfo:
            user, password = userinfo.split(":", 1)
            encoded_password = quote(unquote(password), safe="")
            return f"{scheme}://{user}:{encoded_password}@{hostinfo}"
    return url


if raw_db_url:
    SQLALCHEMY_DATABASE_URL = _normalize_postgres_url(raw_db_url)
    engine = create_engine(
        SQLALCHEMY_DATABASE_URL,
        pool_size=5,
        max_overflow=10,
        pool_recycle=180,
    )
else:
    # On Vercel serverless, /var/task is read-only; /tmp is writable if falling back to SQLite
    if os.getenv("VERCEL"):
        SQLALCHEMY_DATABASE_URL = "sqlite:////tmp/churn_app.db"
    else:
        SQLALCHEMY_DATABASE_URL = DEFAULT_SQLITE_URL
    engine = create_engine(
        SQLALCHEMY_DATABASE_URL,
        connect_args={"check_same_thread": False},
    )

SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)

Base = declarative_base()

_tables_initialized = False


def ensure_tables_exist() -> None:
    """Create database tables once on first use instead of at module import time."""
    global _tables_initialized
    if not _tables_initialized:
        Base.metadata.create_all(bind=engine)
        _tables_initialized = True


def get_db():
    """Yield a SQLAlchemy database session and ensure it is closed after the request."""
    ensure_tables_exist()
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
