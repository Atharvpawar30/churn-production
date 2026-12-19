"""FastAPI application for Customer Churn Prediction & Analytics Platform."""

from contextlib import asynccontextmanager
from datetime import datetime, timezone
import io
from pathlib import Path
import re
import sys
from typing import Any, Optional
import uuid

# Ensure local backend modules resolve whether launched from backend/ or repo root (e.g., Vercel)
BACKEND_DIR = Path(__file__).resolve().parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from fastapi import Depends, FastAPI, File, HTTPException, UploadFile, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.openapi.docs import get_swagger_ui_html
from fastapi.responses import Response
import numpy as np
import pandas as pd
from pydantic import BaseModel, Field, field_validator
from sqlalchemy.orm import Session

from auth import (
    create_access_token,
    get_current_user,
    get_password_hash,
    verify_password,
)
from database import ensure_tables_exist, get_db
from ml_model import predict_churn
from models import ReportHistory, User
from storage import download_csv_from_supabase, upload_csv_to_supabase

@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Warm up database tables/pool on startup so first request is fast."""
    ensure_tables_exist()
    yield


app = FastAPI(
    title="Customer Churn Prediction & Analytics API",
    version="1.0.0",
    description="Authenticated API for scoring customer churn CSVs and managing report history.",
    docs_url=None,
    lifespan=lifespan,
)


@app.get("/docs", include_in_schema=False)
def custom_swagger_ui_html():
    """Serve Swagger UI using unpkg.com CDN assets."""
    return get_swagger_ui_html(
        openapi_url=app.openapi_url,
        title=app.title + " - Swagger UI",
        swagger_js_url="https://unpkg.com/swagger-ui-dist@5/swagger-ui-bundle.js",
        swagger_css_url="https://unpkg.com/swagger-ui-dist@5/swagger-ui.css",
    )

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


class UserCredentials(BaseModel):
    """Request payload for user registration and login."""

    username: str = Field(..., min_length=3, max_length=100)
    password: str = Field(..., min_length=4, max_length=72)

    @field_validator("username")
    @classmethod
    def clean_username(cls, value: str) -> str:
        cleaned = value.strip()
        if len(cleaned) < 3:
            raise ValueError("Username must be at least 3 non-whitespace characters.")
        return cleaned


class RegisterResponse(BaseModel):
    """Response payload for successful registration."""

    message: str
    username: str


class TokenResponse(BaseModel):
    """Response payload for successful login."""

    access_token: str
    token_type: str = "bearer"
    username: str


class ReportHistoryItem(BaseModel):
    """Serialized report metadata item."""

    id: int
    filename: str
    total_customers: int
    high_risk_count: int
    avg_churn_prob: float
    created_at: datetime


class UploadAnalysisResponse(BaseModel):
    """Response payload returned after scoring an uploaded CSV."""

    report_id: int
    filename: str
    total_customers: int
    high_risk_count: int
    medium_risk_count: int
    low_risk_count: int
    avg_churn_prob: float
    created_at: datetime
    preview_rows: int
    preview: list[dict[str, Any]]


def _sanitize_filename(filename: Optional[str]) -> str:
    """Strip directory components and unsafe characters from an uploaded filename."""
    raw_name = Path(filename or "customers.csv").name
    cleaned = re.sub(r"[^A-Za-z0-9._-]", "_", raw_name)
    if not cleaned.lower().endswith(".csv"):
        cleaned = f"{cleaned}.csv"
    return cleaned


def _read_csv_bytes(raw_bytes: bytes) -> pd.DataFrame:
    """Parse uploaded CSV bytes with UTF-8/latin-1 decoding and error handling."""
    if not raw_bytes.strip():
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded CSV file is empty.",
        )

    for encoding in ("utf-8", "utf-8-sig", "latin-1"):
        try:
            text_stream = io.StringIO(raw_bytes.decode(encoding))
            return pd.read_csv(text_stream)
        except UnicodeDecodeError:
            continue
        except (pd.errors.EmptyDataError, pd.errors.ParserError) as exc:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Invalid CSV format: {exc}",
            ) from exc

    raise HTTPException(
        status_code=status.HTTP_400_BAD_REQUEST,
        detail="Could not decode CSV file. Please upload a UTF-8 or Latin-1 encoded CSV.",
    )


def _dataframe_to_json_records(df: pd.DataFrame, max_rows: int = 500) -> list[dict[str, Any]]:
    """Convert DataFrame slice to JSON-serializable records with NaN/Inf mapped to None."""
    subset = df.head(max_rows).copy()
    subset = subset.replace([np.inf, -np.inf], np.nan)
    subset = subset.astype(object).where(pd.notnull(subset), None)
    return subset.to_dict(orient="records")


@app.get("/")
def root() -> dict[str, str]:
    """Root endpoint showing API status and docs link."""
    return {
        "message": "Customer Churn Prediction & Analytics API is running.",
        "docs": "/docs",
        "health": "/health",
    }


@app.get("/health")
def health_check() -> dict[str, str]:
    """Liveness check endpoint."""
    return {"status": "ok"}


@app.post("/register", response_model=RegisterResponse, status_code=status.HTTP_201_CREATED)
def register(payload: UserCredentials, db: Session = Depends(get_db)) -> RegisterResponse:
    """Register a new user with a bcrypt-hashed password."""
    existing_user = db.query(User).filter(User.username == payload.username).first()
    if existing_user is not None:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Username is already taken.",
        )

    try:
        hashed_pw = get_password_hash(payload.password)
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc

    new_user = User(username=payload.username, hashed_password=hashed_pw)
    db.add(new_user)
    db.commit()
    db.refresh(new_user)

    return RegisterResponse(message="Account created successfully.", username=new_user.username)


@app.post("/login", response_model=TokenResponse)
def login(payload: UserCredentials, db: Session = Depends(get_db)) -> TokenResponse:
    """Authenticate user credentials and issue a JWT access token."""
    user = db.query(User).filter(User.username == payload.username).first()
    if user is None or not verify_password(payload.password, user.hashed_password):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid username or password.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    access_token = create_access_token(data={"sub": user.username, "uid": user.id})
    return TokenResponse(access_token=access_token, username=user.username)


@app.post("/upload", response_model=UploadAnalysisResponse)
async def upload_and_analyze(
    file: UploadFile = File(...),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> UploadAnalysisResponse:
    """Score an uploaded customer CSV, persist the enriched report, and return KPIs + preview."""
    original_filename = _sanitize_filename(file.filename)
    if not (file.filename or "").lower().endswith(".csv"):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Only .csv files are supported.",
        )

    raw_bytes = await file.read()
    df = _read_csv_bytes(raw_bytes)

    try:
        scored_df = predict_churn(df)
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc

    timestamp_tag = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    object_key = f"user_{current_user.id}/{timestamp_tag}_{uuid.uuid4().hex[:8]}_{original_filename}"
    csv_bytes = scored_df.to_csv(index=False).encode("utf-8")

    try:
        stored_path = upload_csv_to_supabase(object_key, csv_bytes)
    except RuntimeError as exc:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=str(exc),
        ) from exc

    total_customers = int(len(scored_df))
    high_risk_count = int((scored_df["risk_level"] == "High").sum())
    medium_risk_count = int((scored_df["risk_level"] == "Medium").sum())
    low_risk_count = int((scored_df["risk_level"] == "Low").sum())
    avg_churn_prob = round(float(scored_df["churn_probability"].mean()), 4)

    report = ReportHistory(
        user_id=current_user.id,
        filename=original_filename,
        saved_file_path=stored_path,
        total_customers=total_customers,
        high_risk_count=high_risk_count,
        avg_churn_prob=avg_churn_prob,
    )
    db.add(report)
    db.commit()
    db.refresh(report)

    preview_records = _dataframe_to_json_records(scored_df, max_rows=500)

    return UploadAnalysisResponse(
        report_id=report.id,
        filename=report.filename,
        total_customers=total_customers,
        high_risk_count=high_risk_count,
        medium_risk_count=medium_risk_count,
        low_risk_count=low_risk_count,
        avg_churn_prob=avg_churn_prob,
        created_at=report.created_at,
        preview_rows=len(preview_records),
        preview=preview_records,
    )


@app.get("/history", response_model=list[ReportHistoryItem])
def get_report_history(
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> list[ReportHistoryItem]:
    """Return all past churn reports for the authenticated user, newest first."""
    reports = (
        db.query(ReportHistory)
        .filter(ReportHistory.user_id == current_user.id)
        .order_by(ReportHistory.created_at.desc(), ReportHistory.id.desc())
        .all()
    )
    return [
        ReportHistoryItem(
            id=r.id,
            filename=r.filename,
            total_customers=r.total_customers,
            high_risk_count=r.high_risk_count,
            avg_churn_prob=r.avg_churn_prob,
            created_at=r.created_at,
        )
        for r in reports
    ]


@app.get("/history/{report_id}/download")
def download_report(
    report_id: int,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> Response:
    """Download an enriched CSV report from Supabase Storage for the authenticated owner."""
    report = db.query(ReportHistory).filter(ReportHistory.id == report_id).first()
    if report is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Report not found.",
        )

    if report.user_id != current_user.id:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="You do not have permission to download this report.",
        )

    try:
        csv_bytes = download_csv_from_supabase(report.saved_file_path)
    except FileNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Saved report file is missing from Supabase Storage.",
        ) from exc
    except RuntimeError as exc:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=str(exc),
        ) from exc

    return Response(
        content=csv_bytes,
        media_type="text/csv",
        headers={
            "Content-Disposition": f'attachment; filename="churn_report_{report.filename}"'
        },
    )
