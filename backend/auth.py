"""Authentication utilities: password hashing, JWT creation, and current-user dependency."""

from datetime import datetime, timedelta, timezone
import os
from typing import Optional

import bcrypt
from fastapi import Depends, HTTPException, status
from fastapi.security import OAuth2PasswordBearer
from jose import JWTError, jwt
from passlib.context import CryptContext
from sqlalchemy.orm import Session

from database import get_db
from models import User

SECRET_KEY = os.getenv("JWT_SECRET_KEY", "churn-analytics-dev-secret-key-change-in-prod")
ALGORITHM = "HS256"
ACCESS_TOKEN_EXPIRE_MINUTES = int(os.getenv("ACCESS_TOKEN_EXPIRE_MINUTES", "60"))

pwd_context = CryptContext(schemes=["bcrypt"], deprecated="auto")
oauth2_scheme = OAuth2PasswordBearer(tokenUrl="/login")
_USE_DIRECT_BCRYPT = not hasattr(bcrypt, "__about__")


def _validate_password_bytes(password: str) -> bytes:
    """Encode password to UTF-8 and enforce bcrypt's 72-byte limit."""
    password_bytes = password.encode("utf-8")
    if len(password_bytes) > 72:
        raise ValueError("Password must be 72 bytes or fewer.")
    return password_bytes


def get_password_hash(password: str) -> str:
    """Hash a plaintext password using passlib/bcrypt."""
    password_bytes = _validate_password_bytes(password)
    if _USE_DIRECT_BCRYPT:
        return bcrypt.hashpw(password_bytes, bcrypt.gensalt()).decode("utf-8")
    try:
        return pwd_context.hash(password)
    except (ValueError, AttributeError):
        return bcrypt.hashpw(password_bytes, bcrypt.gensalt()).decode("utf-8")


def verify_password(plain_password: str, hashed_password: str) -> bool:
    """Verify a plaintext password against a stored bcrypt hash."""
    try:
        password_bytes = _validate_password_bytes(plain_password)
    except ValueError:
        return False

    if _USE_DIRECT_BCRYPT:
        return bcrypt.checkpw(password_bytes, hashed_password.encode("utf-8"))
    try:
        return pwd_context.verify(plain_password, hashed_password)
    except (ValueError, AttributeError):
        return bcrypt.checkpw(password_bytes, hashed_password.encode("utf-8"))


def create_access_token(data: dict, expires_delta: Optional[timedelta] = None) -> str:
    """Create a signed JWT access token."""
    to_encode = data.copy()
    expire = datetime.now(timezone.utc) + (
        expires_delta if expires_delta is not None else timedelta(minutes=ACCESS_TOKEN_EXPIRE_MINUTES)
    )
    to_encode.update({"exp": expire})
    return jwt.encode(to_encode, SECRET_KEY, algorithm=ALGORITHM)


def get_current_user(
    token: str = Depends(oauth2_scheme),
    db: Session = Depends(get_db),
) -> User:
    """Decode JWT token and return the authenticated User (from claims or database)."""
    credentials_exception = HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Could not validate credentials",
        headers={"WWW-Authenticate": "Bearer"},
    )
    try:
        payload = jwt.decode(token, SECRET_KEY, algorithms=[ALGORITHM])
        username: Optional[str] = payload.get("sub")
        user_id = payload.get("uid")
        if username is None:
            raise credentials_exception
    except JWTError as exc:
        raise credentials_exception from exc

    if isinstance(user_id, int):
        return User(id=user_id, username=username)

    user = db.query(User).filter(User.username == username).first()
    if user is None:
        raise credentials_exception
    return user
