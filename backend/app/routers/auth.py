"""User authentication & credit ledger router."""
from __future__ import annotations

import re
import uuid

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from app.config import settings
from app.database import get_db
from app.models import CreditBalance, CreditTransaction, User
from app.schemas import (
    AddCreditsRequest,
    AuthResponse,
    LoginRequest,
    SignupRequest,
    UserProfileResponse,
)
from app.services.auth import create_access_token, get_current_user, hash_password, verify_password

router = APIRouter(prefix="/api/auth", tags=["Auth & Credits"])

_EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")


def _get_or_init_balance(user: User, db: Session) -> CreditBalance:
    bal = db.query(CreditBalance).filter(CreditBalance.user_id == user.id).first()
    if not bal:
        bal = CreditBalance(user_id=user.id, credits=settings.free_signup_credits, lifetime_used=0)
        db.add(bal)
        db.add(
            CreditTransaction(
                id=str(uuid.uuid4()),
                user_id=user.id,
                delta=settings.free_signup_credits,
                reason="signup_free_grant",
            )
        )
        db.commit()
        db.refresh(bal)
    return bal


def _build_profile(user: User, db: Session) -> UserProfileResponse:
    bal = _get_or_init_balance(user, db)
    txs = (
        db.query(CreditTransaction)
        .filter(CreditTransaction.user_id == user.id)
        .order_by(CreditTransaction.created_at.desc())
        .limit(15)
        .all()
    )
    return UserProfileResponse(
        id=user.id,
        email=user.email,
        full_name=user.full_name or "",
        tier=user.tier or "free",
        credits=int(bal.credits),
        lifetime_used=int(bal.lifetime_used),
        created_at=user.created_at,
        recent_transactions=[
            {
                "id": t.id,
                "delta": int(t.delta),
                "reason": t.reason,
                "export_id": t.export_id,
                "created_at": t.created_at.isoformat() if t.created_at else None,
            }
            for t in txs
        ],
    )


@router.post("/signup", response_model=AuthResponse, status_code=201)
def signup(payload: SignupRequest, db: Session = Depends(get_db)):
    email = payload.email.strip().lower()
    if not _EMAIL_RE.match(email):
        raise HTTPException(status_code=400, detail="Please enter a valid email address.")
    if len(payload.password) < 6:
        raise HTTPException(status_code=400, detail="Password must be at least 6 characters.")
    if db.query(User).filter(User.email == email).first():
        raise HTTPException(status_code=409, detail="An account with this email already exists. Please sign in.")

    user = User(
        id=str(uuid.uuid4()),
        email=email,
        password_hash=hash_password(payload.password),
        full_name=(payload.full_name or "").strip()[:120],
        tier="free",
    )
    db.add(user)
    db.flush()

    bal = CreditBalance(user_id=user.id, credits=settings.free_signup_credits, lifetime_used=0)
    db.add(bal)
    db.add(
        CreditTransaction(
            id=str(uuid.uuid4()),
            user_id=user.id,
            delta=settings.free_signup_credits,
            reason="signup_free_grant",
        )
    )
    db.commit()
    db.refresh(user)

    token = create_access_token(user.id, user.email)
    return AuthResponse(access_token=token, token_type="bearer", user=_build_profile(user, db))


@router.post("/login", response_model=AuthResponse)
def login(payload: LoginRequest, db: Session = Depends(get_db)):
    email = payload.email.strip().lower()
    user = db.query(User).filter(User.email == email).first()
    if not user or not verify_password(payload.password, user.password_hash):
        raise HTTPException(status_code=401, detail="Invalid email or password.")
    token = create_access_token(user.id, user.email)
    return AuthResponse(access_token=token, token_type="bearer", user=_build_profile(user, db))


@router.get("/me", response_model=UserProfileResponse)
def get_me(user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    return _build_profile(user, db)


@router.post("/credits/add", response_model=UserProfileResponse)
def add_credits_beta(
    payload: AddCreditsRequest,
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """Beta credit-pack top-up (sandbox ledger only — no live payment card settlement)."""
    pack_map = {
        "starter_10": (10, "free"),
        "pro_50": (50, "beta_pro"),
    }
    if payload.pack_id not in pack_map:
        raise HTTPException(status_code=400, detail="Unknown credit pack.")
    amount, new_tier = pack_map[payload.pack_id]
    bal = _get_or_init_balance(user, db)
    bal.credits = int(bal.credits) + amount
    if new_tier == "beta_pro":
        user.tier = "beta_pro"
    db.add(
        CreditTransaction(
            id=str(uuid.uuid4()),
            user_id=user.id,
            delta=amount,
            reason=f"beta_pack_{payload.pack_id}",
        )
    )
    db.commit()
    db.refresh(user)
    return _build_profile(user, db)
