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


class ExportRecord(Base):
    __tablename__ = "exports"

    id = Column(String(36), primary_key=True, default=_uuid)
    conversion_id = Column(String(36), ForeignKey("conversions.id"), nullable=False)
    format = Column(String(20), nullable=False)  # step | iges | stl | sldprt
    filename = Column(String(255), nullable=False)
    file_size_bytes = Column(Integer, default=0)
    is_native = Column(Boolean, default=False)
    validated = Column(Boolean, default=False)
    created_at = Column(DateTime, default=_utcnow)

    conversion = relationship("Conversion", back_populates="exports")


class AppSetting(Base):
    __tablename__ = "app_settings"

    key = Column(String(100), primary_key=True)
    value = Column(Text, nullable=False)
    updated_at = Column(DateTime, default=_utcnow, onupdate=_utcnow)
