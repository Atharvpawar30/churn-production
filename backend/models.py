"""SQLAlchemy ORM models for users and report history."""

from datetime import datetime, timezone
from sqlalchemy import Column, DateTime, Float, ForeignKey, Integer, String
from sqlalchemy.orm import relationship

from database import Base


def utc_now() -> datetime:
    """Return current UTC timestamp (naive UTC for SQLite compatibility)."""
    return datetime.now(timezone.utc).replace(tzinfo=None)


class User(Base):
    """Registered application user."""

    __tablename__ = "users"

    id = Column(Integer, primary_key=True, index=True)
    username = Column(String(100), unique=True, index=True, nullable=False)
    hashed_password = Column(String(255), nullable=False)

    reports = relationship(
        "ReportHistory",
        back_populates="owner",
        cascade="all, delete-orphan",
    )


class ReportHistory(Base):
    """Metadata for an enriched churn analysis CSV generated for a user."""

    __tablename__ = "report_history"

    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(Integer, ForeignKey("users.id"), nullable=False, index=True)
    filename = Column(String(255), nullable=False)
    saved_file_path = Column(String(500), nullable=False)
    total_customers = Column(Integer, nullable=False)
    high_risk_count = Column(Integer, nullable=False)
    avg_churn_prob = Column(Float, nullable=False)
    created_at = Column(DateTime, default=utc_now, nullable=False)

    owner = relationship("User", back_populates="reports")
