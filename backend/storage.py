"""Supabase Storage REST client for storing and retrieving enriched CSV reports."""

import os
from typing import Tuple

import requests

_http_session = requests.Session()
_verified_buckets: set[str] = set()


def _get_supabase_config() -> Tuple[str, str, str]:
    """Read and validate Supabase Storage environment variables."""
    supabase_url = os.getenv("SUPABASE_URL", "").strip().rstrip("/")
    supabase_key = os.getenv("SUPABASE_KEY", "").strip()
    bucket = os.getenv("SUPABASE_BUCKET", "churn-reports").strip() or "churn-reports"

    if not supabase_url or not supabase_key:
        raise RuntimeError(
            "SUPABASE_URL and SUPABASE_KEY must be set in your environment or .env file."
        )
    return supabase_url, supabase_key, bucket


def _auth_headers(supabase_key: str) -> dict[str, str]:
    """Build Supabase API authentication headers."""
    return {
        "apikey": supabase_key,
        "Authorization": f"Bearer {supabase_key}",
    }


def _ensure_bucket_exists(supabase_url: str, supabase_key: str, bucket: str) -> None:
    """Create the private Supabase Storage bucket if it does not already exist (cached per process)."""
    cache_key = f"{supabase_url}|{bucket}"
    if cache_key in _verified_buckets:
        return

    try:
        resp = _http_session.post(
            f"{supabase_url}/storage/v1/bucket",
            headers={**_auth_headers(supabase_key), "Content-Type": "application/json"},
            json={"id": bucket, "name": bucket, "public": False},
            timeout=15,
        )
    except requests.RequestException as exc:
        raise RuntimeError(f"Supabase Storage bucket check failed: {exc}") from exc

    # 200/201 = created, 409 = already exists, 400/403 may occur with anon key if bucket exists
    if resp.status_code not in (200, 201, 400, 403, 409):
        raise RuntimeError(
            f"Failed to verify Supabase bucket '{bucket}' ({resp.status_code}): {resp.text}"
        )
    _verified_buckets.add(cache_key)


def upload_csv_to_supabase(object_path: str, csv_bytes: bytes) -> str:
    """Upload CSV bytes to Supabase Storage and return the stored object path."""
    supabase_url, supabase_key, bucket = _get_supabase_config()
    _ensure_bucket_exists(supabase_url, supabase_key, bucket)

    clean_path = object_path.lstrip("/")
    upload_url = f"{supabase_url}/storage/v1/object/{bucket}/{clean_path}"
    headers = {
        **_auth_headers(supabase_key),
        "Content-Type": "text/csv; charset=utf-8",
        "x-upsert": "true",
    }

    try:
        resp = _http_session.post(upload_url, headers=headers, data=csv_bytes, timeout=30)
    except requests.RequestException as exc:
        raise RuntimeError(f"Supabase Storage upload error: {exc}") from exc

    if resp.status_code not in (200, 201):
        raise RuntimeError(
            f"Supabase Storage upload failed ({resp.status_code}): {resp.text}"
        )
    return clean_path


def download_csv_from_supabase(object_path: str) -> bytes:
    """Download CSV bytes for a stored object path from Supabase Storage."""
    supabase_url, supabase_key, bucket = _get_supabase_config()
    clean_path = object_path.lstrip("/")
    download_url = f"{supabase_url}/storage/v1/object/{bucket}/{clean_path}"

    try:
        resp = _http_session.get(
            download_url,
            headers=_auth_headers(supabase_key),
            timeout=30,
        )
    except requests.RequestException as exc:
        raise RuntimeError(f"Supabase Storage download error: {exc}") from exc
    if resp.status_code == 404:
        raise FileNotFoundError(f"Object '{clean_path}' not found in bucket '{bucket}'.")
    if resp.status_code != 200:
        raise RuntimeError(
            f"Supabase Storage download failed ({resp.status_code}): {resp.text}"
        )
    return resp.content
