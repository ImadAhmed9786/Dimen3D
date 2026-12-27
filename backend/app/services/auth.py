"""Password hashing (scrypt) and HS256 JWT authentication utilities (zero extra deps)."""
from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import secrets
import time
from typing import Any, Dict, Optional

from fastapi import Depends, HTTPException, Query, Request
from sqlalchemy.orm import Session

from app.config import DATA_DIR, settings
from app.database import get_db
from app.models import User

_SECRET_FILE = DATA_DIR / ".jwt_secret"


def _get_jwt_secret() -> str:
    if settings.jwt_secret and len(settings.jwt_secret) >= 16:
        return settings.jwt_secret
    env_s = os.environ.get("DIMEN3D_JWT_SECRET")
    if env_s and len(env_s) >= 16:
        return env_s
    if _SECRET_FILE.is_file():
        saved = _SECRET_FILE.read_text(encoding="utf-8").strip()
        if len(saved) >= 32:
            return saved
    generated = secrets.token_urlsafe(48)
    try:
        _SECRET_FILE.write_text(generated, encoding="utf-8")
    except Exception:
        pass
    return generated


def hash_password(password: str) -> str:
    salt = secrets.token_bytes(16)
    dk = hashlib.scrypt(password.encode("utf-8"), salt=salt, n=2**14, r=8, p=1, dklen=32)
    return f"scrypt${base64.urlsafe_b64encode(salt).decode()}${base64.urlsafe_b64encode(dk).decode()}"


def verify_password(password: str, stored_hash: str) -> bool:
    try:
        algo, salt_b64, dk_b64 = stored_hash.split("$", 2)
        if algo != "scrypt":
            return False
        salt = base64.urlsafe_b64decode(salt_b64.encode())
        expected = base64.urlsafe_b64decode(dk_b64.encode())
        actual = hashlib.scrypt(password.encode("utf-8"), salt=salt, n=2**14, r=8, p=1, dklen=32)
        return hmac.compare_digest(actual, expected)
    except Exception:
        return False


def _b64url_encode(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def _b64url_decode(s: str) -> bytes:
    pad = "=" * ((4 - len(s) % 4) % 4)
    return base64.urlsafe_b64decode((s + pad).encode("ascii"))


def create_access_token(user_id: str, email: str, expire_hours: Optional[int] = None) -> str:
    now = int(time.time())
    exp = now + int((expire_hours or settings.jwt_expire_hours) * 3600)
    header = {"alg": "HS256", "typ": "JWT"}
    payload = {"sub": user_id, "email": email, "iat": now, "exp": exp}
    h_b64 = _b64url_encode(json.dumps(header, separators=(",", ":")).encode("utf-8"))
    p_b64 = _b64url_encode(json.dumps(payload, separators=(",", ":")).encode("utf-8"))
    signing_input = f"{h_b64}.{p_b64}".encode("ascii")
    sig = hmac.new(_get_jwt_secret().encode("utf-8"), signing_input, hashlib.sha256).digest()
    return f"{h_b64}.{p_b64}.{_b64url_encode(sig)}"


def decode_access_token(token: str) -> Dict[str, Any]:
    parts = token.split(".")
    if len(parts) != 3:
        raise ValueError("Malformed JWT token.")
    h_b64, p_b64, s_b64 = parts
    signing_input = f"{h_b64}.{p_b64}".encode("ascii")
    expected_sig = hmac.new(_get_jwt_secret().encode("utf-8"), signing_input, hashlib.sha256).digest()
    actual_sig = _b64url_decode(s_b64)
    if not hmac.compare_digest(actual_sig, expected_sig):
        raise ValueError("Invalid JWT signature.")
    payload = json.loads(_b64url_decode(p_b64).decode("utf-8"))
    if int(payload.get("exp", 0)) < int(time.time()):
        raise ValueError("JWT token expired.")
    if not payload.get("sub"):
        raise ValueError("JWT token missing subject.")
    return payload


def _extract_bearer(request: Request, token_query: Optional[str] = None) -> Optional[str]:
    auth_header = request.headers.get("Authorization") or ""
    if auth_header.lower().startswith("bearer "):
        return auth_header[7:].strip()
    if token_query:
        return token_query.strip()
    return None


def get_optional_user(
    request: Request,
    token: Optional[str] = Query(default=None),
    db: Session = Depends(get_db),
) -> Optional[User]:
    raw = _extract_bearer(request, token)
    if not raw:
        return None
    try:
        payload = decode_access_token(raw)
        return db.query(User).filter(User.id == str(payload["sub"])).first()
    except Exception:
        return None


def get_current_user(
    request: Request,
    token: Optional[str] = Query(default=None),
    db: Session = Depends(get_db),
) -> User:
    raw = _extract_bearer(request, token)
    if not raw:
        raise HTTPException(
            status_code=401,
            detail="Authentication required to export CAD files. Sign in or create a free account (3 free exports included).",
        )
    try:
        payload = decode_access_token(raw)
    except Exception as exc:
        raise HTTPException(status_code=401, detail=f"Invalid or expired session: {exc}")
    user = db.query(User).filter(User.id == str(payload["sub"])).first()
    if not user:
        raise HTTPException(status_code=401, detail="Account not found. Please sign in again.")
    return user
