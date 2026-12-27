"""SQLAlchemy ORM models for DIMEN3D."""
from __future__ import annotations

import uuid
from datetime import datetime, timezone

from sqlalchemy import Column, String, Integer, Float, DateTime, Text, ForeignKey, Boolean
from sqlalchemy.orm import relationship

from app.database import Base


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def _uuid() -> str:
    return str(uuid.uuid4())


class Project(Base):
    __tablename__ = "projects"

    id = Column(String(36), primary_key=True, default=_uuid)
    name = Column(String(200), nullable=False)
    description = Column(Text, default="")
    units = Column(String(10), default="mm")
    projection = Column(String(20), default="third_angle")
    created_at = Column(DateTime, default=_utcnow)
    updated_at = Column(DateTime, default=_utcnow, onupdate=_utcnow)

    conversions = relationship("Conversion", back_populates="project", cascade="all, delete-orphan")


class Conversion(Base):
    __tablename__ = "conversions"

    id = Column(String(36), primary_key=True, default=_uuid)
    project_id = Column(String(36), ForeignKey("projects.id"), nullable=True)
    original_filename = Column(String(255), nullable=False)
    stored_filename = Column(String(255), nullable=False)
    file_extension = Column(String(20), nullable=False)
    file_size_bytes = Column(Integer, default=0)
    mime_type = Column(String(100), default="application/octet-stream")
    preview_filename = Column(String(255), nullable=True)
    status = Column(String(40), default="uploaded")
    # uploaded | analyzing | awaiting_verification | reconstructing | completed | failed
    error_message = Column(Text, nullable=True)
    units = Column(String(10), default="mm")
    projection = Column(String(20), default="third_angle")
    drawing_width_px = Column(Integer, nullable=True)
    drawing_height_px = Column(Integer, nullable=True)
    analysis_json = Column(Text, nullable=True)       # Vision + OCR + Multi-view result
    dimensions_json = Column(Text, nullable=True)     # Verified/extracted dimensions
    parameters_json = Column(Text, nullable=True)     # Active parametric CAD model recipe
    cad_result_json = Column(Text, nullable=True)     # Mesh + edges + topology + properties
    report_json = Column(Text, nullable=True)         # Validation & reconstruction report
    history_json = Column(Text, nullable=True)        # Undo/redo snapshot stack for parametric editing
    confidence_score = Column(Float, nullable=True)
    is_solid_valid = Column(Boolean, default=False)
    created_at = Column(DateTime, default=_utcnow)
    updated_at = Column(DateTime, default=_utcnow, onupdate=_utcnow)

    project = relationship("Project", back_populates="conversions")
    exports = relationship("ExportRecord", back_populates="conversion", cascade="all, delete-orphan")


class User(Base):
    __tablename__ = "users"

    id = Column(String(36), primary_key=True, default=_uuid)
    email = Column(String(255), unique=True, nullable=False, index=True)
    password_hash = Column(String(255), nullable=False)
    full_name = Column(String(120), default="")
    tier = Column(String(30), default="free")  # free | beta_pro
    created_at = Column(DateTime, default=_utcnow)

    credit_balance = relationship("CreditBalance", back_populates="user", uselist=False, cascade="all, delete-orphan")
    transactions = relationship("CreditTransaction", back_populates="user", cascade="all, delete-orphan")


class CreditBalance(Base):
    __tablename__ = "credit_balances"

    user_id = Column(String(36), ForeignKey("users.id"), primary_key=True)
    credits = Column(Integer, nullable=False, default=3)
    lifetime_used = Column(Integer, nullable=False, default=0)
    updated_at = Column(DateTime, default=_utcnow, onupdate=_utcnow)

    user = relationship("User", back_populates="credit_balance")


class CreditTransaction(Base):
    __tablename__ = "credit_transactions"

    id = Column(String(36), primary_key=True, default=_uuid)
    user_id = Column(String(36), ForeignKey("users.id"), nullable=False, index=True)
    delta = Column(Integer, nullable=False)
    reason = Column(String(120), nullable=False)
    export_id = Column(String(36), nullable=True)
    created_at = Column(DateTime, default=_utcnow)

    user = relationship("User", back_populates="transactions")


class ExportRecord(Base):
    __tablename__ = "exports"

    id = Column(String(36), primary_key=True, default=_uuid)
    conversion_id = Column(String(36), ForeignKey("conversions.id"), nullable=False)
    user_id = Column(String(36), ForeignKey("users.id"), nullable=True, index=True)
    format = Column(String(20), nullable=False)  # step | iges | stl | dxf | sldprt
    filename = Column(String(255), nullable=False)
    file_size_bytes = Column(Integer, default=0)
    is_native = Column(Boolean, default=False)
    validated = Column(Boolean, default=False)
    verification_status = Column(String(40), nullable=True)
    override_used = Column(Boolean, default=False)
    override_at = Column(DateTime, nullable=True)
    override_unverified_json = Column(Text, nullable=True)
    traceability_json = Column(Text, nullable=True)
    created_at = Column(DateTime, default=_utcnow)

    conversion = relationship("Conversion", back_populates="exports")


class AppSetting(Base):
    __tablename__ = "app_settings"

    key = Column(String(100), primary_key=True)
    value = Column(Text, nullable=False)
    updated_at = Column(DateTime, default=_utcnow, onupdate=_utcnow)
