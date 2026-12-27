"""Pydantic schemas for DIMEN3D API contracts."""
from __future__ import annotations

from datetime import datetime
from typing import Any, Optional, List, Dict, Literal
from pydantic import BaseModel, Field


class ProjectCreate(BaseModel):
    name: str = Field(..., min_length=1, max_length=200)
    description: str = ""
    units: Literal["mm", "in"] = "mm"
    projection: Literal["first_angle", "third_angle"] = "third_angle"


class ProjectUpdate(BaseModel):
    name: Optional[str] = Field(None, min_length=1, max_length=200)
    description: Optional[str] = None
    units: Optional[Literal["mm", "in"]] = None
    projection: Optional[Literal["first_angle", "third_angle"]] = None


class ProjectResponse(BaseModel):
    id: str
    name: str
    description: str
    units: str
    projection: str
    conversion_count: int = 0
    created_at: datetime
    updated_at: datetime

    class Config:
        from_attributes = True


class ExtractedDimension(BaseModel):
    id: str
    label: str
    kind: Literal[
        "length", "width", "height", "diameter", "radius",
        "hole_depth", "hole_spacing", "wall_thickness",
        "angle", "fillet_radius", "chamfer", "thread", "slot_width", "slot_length", "unknown",
    ] = "unknown"
    value: float
    unit: Literal["mm", "in", "deg"] = "mm"
    raw_text: str = ""
    source: Literal["explicit_vector", "explicit_ocr", "geometry_measured", "user_defined"] = "explicit_vector"
    confidence: float = Field(default=0.9, ge=0.0, le=1.0)
    tolerance: Optional[str] = None
    view: Optional[str] = None
    verified: bool = False
    notes: Optional[str] = None


class HoleFeature(BaseModel):
    id: str
    label: str = "Hole"
    x: float = 0.0
    y: float = 0.0
    diameter: float = 10.0
    depth: Optional[float] = None  # None = through-hole
    pattern: Optional[str] = None  # none | linear | circular
    count: int = 1
    position_source: Optional[str] = None  # vector | raster-measured | pattern-inferred | engineer-confirmed
    pattern_symmetric: Optional[bool] = None
    callout_delta_mm: Optional[float] = None


class SlotFeature(BaseModel):
    id: str
    label: str = "Slot"
    x: float = 0.0
    y: float = 0.0
    length: float = 20.0
    width: float = 8.0
    depth: Optional[float] = None  # None = through-slot


class SketchEntity(BaseModel):
    """2D parametric sketch primitive in local sketch-plane coordinates (mm)."""
    id: str = ""
    kind: Literal["line", "rect", "circle", "arc", "slot"]
    # Line / Arc endpoints
    x1: Optional[float] = None
    y1: Optional[float] = None
    x2: Optional[float] = None
    y2: Optional[float] = None
    xm: Optional[float] = None  # 3-point arc midpoint
    ym: Optional[float] = None
    # Rect / Circle / Slot center & dimensions
    cx: float = 0.0
    cy: float = 0.0
    w: Optional[float] = None
    h: Optional[float] = None
    r: Optional[float] = None
    length: Optional[float] = None
    width: Optional[float] = None
    angle_deg: float = 0.0


class SketchConstraint(BaseModel):
    """Geometric / dimensional constraint applied before B-Rep profile construction."""
    id: str = ""
    kind: Literal["horizontal", "vertical", "equal", "concentric", "fix_center", "distance"]
    entity_id: str
    target_id: Optional[str] = None
    value: Optional[float] = None


class SketchPlaneRef(BaseModel):
    """Reference plane or selected B-Rep planar face frame for a sketch or hole."""
    kind: Literal["plane", "face"] = "plane"
    plane: Literal["XY", "XZ", "YZ"] = "XY"
    offset: float = 0.0
    # Optional dynamic face attachment so editing parent length/width/height keeps child attached!
    auto_face_side: Optional[Literal["+X", "-X", "+Y", "-Y", "+Z", "-Z"]] = None
    # Face-frame vectors in world CAD mm (Z-up)
    origin: List[float] = Field(default_factory=lambda: [0.0, 0.0, 0.0])
    normal: List[float] = Field(default_factory=lambda: [0.0, 0.0, 1.0])
    x_dir: List[float] = Field(default_factory=lambda: [1.0, 0.0, 0.0])
    face_id: Optional[int] = None


class CadOperation(BaseModel):
    """Genuine parametric OpenCASCADE modeling operation applied after the base solid."""
    id: str
    name: str
    op_type: Literal[
        "extrude_boss", "extrude_cut", "revolve_boss", "revolve_cut",
        "hole", "fillet", "chamfer", "linear_pattern", "circular_pattern", "transform",
    ]
    suppressed: bool = False
    sketch_plane: Optional[SketchPlaneRef] = None
    entities: List[SketchEntity] = Field(default_factory=list)
    constraints: List[SketchConstraint] = Field(default_factory=list)
    parent_op_id: Optional[str] = None
    params: Dict[str, Any] = Field(default_factory=dict)


class ParametricModelSpec(BaseModel):
    """Editable parametric CAD recipe executed by the genuine OpenCASCADE kernel."""
    part_type: Literal[
        "plate_with_holes", "block", "cylinder_flange", "l_bracket",
        "revolved_shaft", "enclosure_shell", "stepped_block", "slotted_rib_bracket",
        "flanged_boss_bracket", "revolved_housing", "revolved_vessel", "custom_profile",
        "custom_script", "multiview_feature_graph",
    ] = "plate_with_holes"
    part_name: str = "Reconstructed Part"
    classification_note: Optional[str] = None
    profile_polygon: List[List[float]] = Field(default_factory=list)
    profile_holes: List[List[List[float]]] = Field(default_factory=list)
    cad_script: Optional[str] = None
    script_params: Dict[str, float] = Field(default_factory=dict)
    feature_graph: Dict[str, Any] = Field(default_factory=dict)
    units: Literal["mm", "in"] = "mm"
    projection: Literal["first_angle", "third_angle"] = "third_angle"

    # Primary dimensions (in mm internally)
    length: float = Field(default=100.0, gt=0.1, le=10000.0)
    width: float = Field(default=60.0, gt=0.1, le=10000.0)
    height: float = Field(default=12.0, gt=0.1, le=10000.0)

    # Secondary / cylindrical / bracket / enclosure dimensions
    outer_diameter: float = Field(default=80.0, gt=0.1, le=10000.0)
    inner_diameter: float = Field(default=30.0, ge=0.0, le=9999.0)
    boss_diameter: float = Field(default=44.0, ge=0.0, le=9999.0)
    boss_height: float = Field(default=18.0, ge=0.0, le=5000.0)
    wall_thickness: float = Field(default=4.0, ge=0.5, le=1000.0)
    step_height: float = Field(default=20.0, ge=0.0, le=5000.0)
    step_length: float = Field(default=40.0, ge=0.0, le=9999.0)

    # Slotted rib bracket parameters (in mm)
    slot_length: float = Field(default=108.0, gt=1.0, le=5000.0)
    base_outer_radius: float = Field(default=34.0, gt=1.0, le=2000.0)
    slot_inner_radius: float = Field(default=15.0, gt=0.5, le=1999.0)
    boss_offset_y: float = Field(default=76.0, gt=1.0, le=5000.0)
    boss_outer_radius: float = Field(default=25.0, gt=1.0, le=2000.0)
    boss_hole_diameter: float = Field(default=18.0, gt=0.5, le=1999.0)
    boss_depth: float = Field(default=34.0, gt=0.5, le=5000.0)
    rib_depth: float = Field(default=22.0, gt=0.5, le=5000.0)

    # Revolved stepped flanged housing parameters (in mm)
    overall_height: float = Field(default=214.5, gt=1.0, le=10000.0)
    body_length: float = Field(default=111.0, gt=1.0, le=10000.0)
    foot_length: float = Field(default=162.0, gt=1.0, le=10000.0)
    bore_rear_d: float = Field(default=98.0, gt=1.0, le=9999.0)
    bore_mid_d: float = Field(default=106.0, gt=1.0, le=9999.0)
    bore_front_d: float = Field(default=150.0, gt=1.0, le=9999.0)
    rear_wall_len: float = Field(default=20.0, gt=1.0, le=5000.0)
    cavity_len: float = Field(default=94.0, gt=1.0, le=10000.0)
    groove_width: float = Field(default=1.0, ge=0.2, le=100.0)
    step_width: float = Field(default=3.0, ge=0.2, le=200.0)

    # Edge treatments
    fillet_radius: float = Field(default=0.0, ge=0.0, le=500.0)
    chamfer_size: float = Field(default=0.0, ge=0.0, le=500.0)

    # Pattern / mirror
    mirror_x: bool = False
    mirror_y: bool = False
    hole_pattern_type: Literal["none", "corners", "linear", "circular"] = "none"
    hole_pattern_count: int = Field(default=4, ge=0, le=64)
    hole_pattern_diameter: float = Field(default=8.0, gt=0.1, le=5000.0)
    hole_pattern_pcd: float = Field(default=58.0, gt=0.1, le=10000.0)
    hole_margin: float = Field(default=0.0, ge=0.0, le=1000.0)

    # Explicit features
    holes: List[HoleFeature] = Field(default_factory=list)
    slots: List[SlotFeature] = Field(default_factory=list)
    # Post-generation parametric CAD feature history (sketches, bosses, cuts, revolves, holes, fillets, patterns, transforms)
    operations: List[CadOperation] = Field(default_factory=list)


class VerifyDimensionsRequest(BaseModel):
    dimensions: List[ExtractedDimension]
    units: Optional[Literal["mm", "in"]] = None
    projection: Optional[Literal["first_angle", "third_angle"]] = None
    parameters: Optional[ParametricModelSpec] = None


class ReconstructRequest(BaseModel):
    parameters: ParametricModelSpec
    dimensions: Optional[List[ExtractedDimension]] = None


class ExportRequest(BaseModel):
    format: Literal["step", "iges", "stl", "dxf", "sldprt"]
    override: bool = False
    override_reason: Optional[str] = None


class OperationMoveRequest(BaseModel):
    direction: Literal["up", "down"]


class AnnotationUpdateRequest(BaseModel):
    """Interactive dimension annotation correction / confirm / reject / reassign request."""
    annotation_id: str
    action: Literal["update", "confirm", "reject_inference", "add_missing"] = "update"
    value: Optional[float] = Field(None, gt=0.05, le=10000.0)
    unit: Optional[Literal["mm", "in", "deg"]] = "mm"
    kind: Optional[str] = None
    feature_id: Optional[str] = None
    raw_text: Optional[str] = None
    rebuild_solid: bool = True


class ExportRecordResponse(BaseModel):
    id: str
    conversion_id: str
    format: str
    filename: str
    file_size_bytes: int
    is_native: bool
    validated: bool
    created_at: datetime
    download_url: str
    credits_remaining: Optional[int] = None
    verification_status: Optional[str] = None
    override_used: bool = False
    override_at: Optional[datetime] = None
    override_unverified_items: List[str] = Field(default_factory=list)
    traceability: List[Dict[str, Any]] = Field(default_factory=list)

    class Config:
        from_attributes = True


class SignupRequest(BaseModel):
    email: str = Field(..., min_length=4, max_length=255)
    password: str = Field(..., min_length=6, max_length=200)
    full_name: str = ""


class LoginRequest(BaseModel):
    email: str = Field(..., min_length=4, max_length=255)
    password: str = Field(..., min_length=1, max_length=200)


class AddCreditsRequest(BaseModel):
    pack_id: Literal["starter_10", "pro_50"]


class UserProfileResponse(BaseModel):
    id: str
    email: str
    full_name: str
    tier: str
    credits: int
    lifetime_used: int
    created_at: datetime
    recent_transactions: List[Dict[str, Any]] = Field(default_factory=list)


class AuthResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"
    user: UserProfileResponse


class ConversionSummary(BaseModel):
    id: str
    project_id: Optional[str]
    original_filename: str
    file_extension: str
    file_size_bytes: int
    status: str
    units: str
    projection: str
    confidence_score: Optional[float]
    is_solid_valid: bool
    has_preview: bool
    error_message: Optional[str]
    created_at: datetime
    updated_at: datetime


class ConversionDetail(ConversionSummary):
    preview_url: Optional[str] = None
    analysis: Optional[Dict[str, Any]] = None
    dimensions: List[Dict[str, Any]] = Field(default_factory=list)
    detected_dimensions: List[Dict[str, Any]] = Field(default_factory=list)
    dimension_overlay: Optional[Dict[str, Any]] = None
    parameters: Optional[Dict[str, Any]] = None
    cad_result: Optional[Dict[str, Any]] = None
    report: Optional[Dict[str, Any]] = None
    exports: List[ExportRecordResponse] = Field(default_factory=list)
    undo_count: int = 0
    redo_count: int = 0
    last_history_label: Optional[str] = None


class SettingsUpdate(BaseModel):
    default_units: Optional[Literal["mm", "in"]] = None
    default_projection: Optional[Literal["first_angle", "third_angle"]] = None
    gemini_api_key: Optional[str] = None


class EstimateMissingRequest(BaseModel):
    parameters: ParametricModelSpec
    anchor_mm: Optional[float] = Field(None, gt=0.1, le=10000.0)
    anchor_axis: Literal["front_w", "front_h", "top_w", "top_h", "side_w", "side_h"] = "front_w"
    apply_aspect_ratio: bool = False
    use_ai_vision: bool = False


class RotateRequest(BaseModel):
    degrees: Literal[90, 180, 270] = 90


class PdfBreakdownRequest(BaseModel):
    page_indices: List[int] = Field(..., min_length=1, max_length=60)
    project_name: Optional[str] = None
    auto_analyze: bool = True
    auto_build: bool = True
    use_ai_coder: bool = False


class PdfBreakdownPageRequest(BaseModel):
    page_index: int = Field(..., ge=0, le=500)
    project_id: Optional[str] = None
    project_name: Optional[str] = None
    auto_analyze: bool = True
    auto_build: bool = True
    use_ai_coder: bool = False
