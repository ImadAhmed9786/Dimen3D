export type Units = 'mm' | 'in';
export type Projection = 'first_angle' | 'third_angle';
export type ConversionStatus =
  | 'uploaded'
  | 'analyzing'
  | 'awaiting_verification'
  | 'reconstructing'
  | 'completed'
  | 'failed';

export type PartType =
  | 'plate_with_holes'
  | 'block'
  | 'cylinder_flange'
  | 'l_bracket'
  | 'revolved_shaft'
  | 'enclosure_shell'
  | 'stepped_block'
  | 'slotted_rib_bracket'
  | 'flanged_boss_bracket'
  | 'revolved_housing'
  | 'revolved_vessel'
  | 'custom_profile'
  | 'custom_script'
  | 'multiview_feature_graph';

export interface MissingDimEntry {
  key: string;
  label: string;
  value: number;
  suggested_by_aspect_ratio: number | null;
  formula: string | null;
  status: 'explicit' | 'aspect_ratio_estimated' | 'missing';
  confidence: number;
  note: string;
}

export interface EvidenceGuard {
  weak: boolean;
  question: string;
  reasons: string[];
}

export interface EstimateMissingResult {
  part_type: PartType;
  anchor_mm: number;
  anchor_axis: string;
  mm_per_px: number | null;
  missing_count: number;
  resolution: MissingDimEntry[];
  updated_parameters: ParametricModelSpec;
  ai_vision_used: boolean;
  ai_reasoning: string | null;
  evidence_guard_blocked?: boolean;
  evidence_guard_question?: string;
}

export type DimensionKind =
  | 'length'
  | 'width'
  | 'height'
  | 'diameter'
  | 'radius'
  | 'hole_depth'
  | 'hole_spacing'
  | 'wall_thickness'
  | 'angle'
  | 'fillet_radius'
  | 'chamfer'
  | 'thread'
  | 'slot_width'
  | 'slot_length'
  | 'unknown';

export interface Project {
  id: string;
  name: string;
  description: string;
  units: Units;
  projection: Projection;
  conversion_count: number;
  created_at: string;
  updated_at: string;
}

export interface ExtractedDimension {
  id: string;
  label: string;
  kind: DimensionKind;
  value: number;
  unit: 'mm' | 'in' | 'deg';
  raw_text: string;
  source: 'explicit_vector' | 'explicit_ocr' | 'geometry_measured' | 'user_defined';
  confidence: number;
  tolerance?: string | null;
  view?: string | null;
  verified: boolean;
  notes?: string | null;
}

export interface HoleFeature {
  id: string;
  label: string;
  x: number;
  y: number;
  diameter: number;
  depth?: number | null;
  pattern?: string | null;
  count: number;
}

export interface SlotFeature {
  id: string;
  label: string;
  x: number;
  y: number;
  length: number;
  width: number;
  depth?: number | null;
}

export interface SketchEntity {
  id: string;
  kind: 'line' | 'rect' | 'circle' | 'arc' | 'slot';
  x1?: number;
  y1?: number;
  x2?: number;
  y2?: number;
  xm?: number;
  ym?: number;
  cx: number;
  cy: number;
  w?: number;
  h?: number;
  r?: number;
  length?: number;
  width?: number;
  angle_deg?: number;
}

export interface SketchConstraint {
  id: string;
  kind: 'horizontal' | 'vertical' | 'equal' | 'concentric' | 'fix_center' | 'distance';
  entity_id: string;
  target_id?: string;
  value?: number;
}

export interface SketchPlaneRef {
  kind: 'plane' | 'face';
  plane: 'XY' | 'XZ' | 'YZ';
  offset: number;
  auto_face_side?: '+X' | '-X' | '+Y' | '-Y' | '+Z' | '-Z' | null;
  origin: number[];
  normal: number[];
  x_dir: number[];
  face_id?: number | null;
}

export type CadOpType =
  | 'extrude_boss'
  | 'extrude_cut'
  | 'revolve_boss'
  | 'revolve_cut'
  | 'hole'
  | 'fillet'
  | 'chamfer'
  | 'linear_pattern'
  | 'circular_pattern'
  | 'transform';

export interface CadOperation {
  id: string;
  name: string;
  op_type: CadOpType;
  suppressed?: boolean;
  sketch_plane?: SketchPlaneRef | null;
  entities?: SketchEntity[];
  constraints?: SketchConstraint[];
  parent_op_id?: string | null;
  params: Record<string, unknown>;
}

export interface TopologyFace {
  id: number;
  kind: 'plane' | 'cylinder' | 'cone' | 'other';
  center: number[];
  normal: number[];
  x_dir: number[];
  area: number;
  radius?: number;
  diameter?: number;
}

export interface TopologyEdge {
  id: number;
  kind: string;
  length: number;
  radius?: number;
  center: number[];
  start: number[];
  end: number[];
  pts: number[][];
}

export interface TopologyVertex {
  id: number;
  pos: number[];
}

export interface CadTopology {
  faces: TopologyFace[];
  edges: TopologyEdge[];
  vertices: TopologyVertex[];
}

export interface ParametricModelSpec {
  part_type: PartType;
  part_name: string;
  classification_note?: string | null;
  profile_polygon?: number[][];
  profile_holes?: number[][][];
  cad_script?: string | null;
  script_params?: Record<string, number>;
  feature_graph?: Record<string, unknown>;
  units: Units;
  projection: Projection;
  length: number;
  width: number;
  height: number;
  outer_diameter: number;
  inner_diameter: number;
  boss_diameter: number;
  boss_height: number;
  wall_thickness: number;
  step_height: number;
  step_length: number;
  slot_length?: number;
  base_outer_radius?: number;
  slot_inner_radius?: number;
  boss_offset_y?: number;
  boss_outer_radius?: number;
  boss_hole_diameter?: number;
  boss_depth?: number;
  rib_depth?: number;
  overall_height?: number;
  body_length?: number;
  foot_length?: number;
  bore_rear_d?: number;
  bore_mid_d?: number;
  bore_front_d?: number;
  rear_wall_len?: number;
  cavity_len?: number;
  groove_width?: number;
  step_width?: number;
  fillet_radius: number;
  chamfer_size: number;
  mirror_x: boolean;
  mirror_y: boolean;
  hole_pattern_type: 'none' | 'corners' | 'linear' | 'circular';
  hole_pattern_count: number;
  hole_pattern_diameter: number;
  hole_pattern_pcd: number;
  hole_margin: number;
  holes: HoleFeature[];
  slots: SlotFeature[];
  operations?: CadOperation[];
}

export interface CadFeatureNode {
  id: string;
  name: string;
  type: string;
  parameters: Record<string, unknown>;
  status: 'ok' | 'warning' | 'suppressed';
  note?: string;
  editable?: boolean;
  suppressed?: boolean;
}

export interface CadMesh {
  vertices: number[];
  indices: number[];
  edges: number[];
  face_tri_ids?: number[];
  vertex_count: number;
  triangle_count: number;
  edge_segment_count: number;
  topology?: CadTopology;
}

export interface MassProperties {
  volume_cm3: number;
  aluminum_6061_kg: number;
  mild_steel_kg: number;
  densities_g_cm3?: { aluminum_6061: number; mild_steel: number };
}

export interface OverlayAnnotation {
  id: string;
  raw_text: string;
  value: number | null;
  unit: string;
  kind: string;
  origin_status: 'explicit' | 'inferred' | 'assumed' | 'user_supplied' | 'needs_input';
  confidence: number;
  feature_id: string | null;
  feature_type: string | null;
  feature_location: number[] | null;
  view: string;
  bbox_px: { x: number; y: number; w: number; h: number } | null;
  x?: number | null;
  y?: number | null;
  group_id: string | null;
  propagated_from_id: string | null;
  note: string;
  needs_input: boolean;
}

export interface EqualityGroup {
  group_id: string;
  feature_type: string;
  pattern_type: string;
  member_ids: string[];
  member_count: number;
  confidence: number;
  has_conflict: boolean;
  propagated_roles: Array<{
    role: string;
    value_mm: number;
    source_feature_id: string;
    propagated_to: string[];
    shared_callout_matched: boolean;
    confidence: number;
  }>;
}

export interface DimensionOverlay {
  image_width_px: number | null;
  image_height_px: number | null;
  annotations: OverlayAnnotation[];
  available_features: Array<{ id: string; feature_type: string; source_view: string }>;
  groups: EqualityGroup[];
  conflicts: Array<{
    group_id: string;
    feature_type: string;
    role: string;
    severity: string;
    values_mm: number[];
    message: string;
  }>;
  missing_dimensions: Array<{
    feature_id: string;
    feature_type: string;
    missing_role: string;
    prompt: string;
    source_view: string;
  }>;
  needs_confirmation: Array<{
    feature_id: string;
    candidate_group_anchor: string;
    feature_type: string;
    rel_size_diff_pct: number;
    reason: string;
  }>;
  summary: {
    total: number;
    explicit: number;
    inferred: number;
    assumed: number;
    user_supplied: number;
    needs_input: number;
    conflicts: number;
    missing: number;
  };
}

export interface DetectedDimensionItem {
  key: string;
  scope: 'param' | 'hole_diameter' | 'hole_depth' | 'slot_depth';
  index?: number;
  label: string;
  category: string;
  value: number;
  unit: string;
  source: 'parsed' | 'estimated';
  confidence: number;
  warning?: string | null;
}

export interface UserProfile {
  id: string;
  email: string;
  full_name: string;
  tier: string;
  credits: number;
  lifetime_used: number;
  created_at: string;
  recent_transactions: Array<{
    id: string;
    delta: number;
    reason: string;
    export_id: string | null;
    created_at: string | null;
  }>;
}

export interface AuthResponse {
  access_token: string;
  token_type: string;
  user: UserProfile;
}

export interface SolidProperties {
  is_valid_solid: boolean;
  volume_mm3: number;
  surface_area_mm2: number;
  mass_properties?: MassProperties;
  bounding_box: {
    min_x: number;
    min_y: number;
    min_z: number;
    max_x: number;
    max_y: number;
    max_z: number;
    size_x: number;
    size_y: number;
    size_z: number;
  };
  face_count: number;
  edge_count: number;
  vertex_count: number;
}

export interface CadResult {
  kernel: string;
  part_name: string;
  part_type: PartType;
  feature_tree: CadFeatureNode[];
  mesh: CadMesh;
  properties: SolidProperties;
  is_placeholder?: boolean;
}

export interface ExportRecord {
  id: string;
  conversion_id: string;
  format: 'step' | 'iges' | 'stl' | 'dxf' | 'sldprt';
  filename: string;
  file_size_bytes: number;
  is_native: boolean;
  validated: boolean;
  created_at: string;
  download_url: string;
  credits_remaining?: number | null;
}

export interface ValidationReport {
  generated_at: string;
  source_filename: string;
  kernel: string;
  is_valid_solid: boolean;
  confidence_score: number;
  extracted_dimension_count: number;
  recognised_features: string[];
  missing_information: string[];
  warnings: string[];
  inconsistencies: string[];
  assumptions: string[];
  discrepancies: string[];
  dimensional_checks: Array<{
    parameter: string;
    expected_mm: number;
    actual_mm: number;
    delta_mm: number;
    status: string;
  }>;
  accuracy_status?: 'VERIFIED' | 'NEEDS_CORRECTION' | 'INSUFFICIENT_INFO';
  verification_status?: string;
  preview_is_placeholder?: boolean;
  placeholder_reason?: string;
  verification_image_url?: string;
  checks?: Record<string, Record<string, unknown>>;
  iteration_history?: Array<{
    iteration: number;
    critic_verdict: string;
    accuracy_status: string;
    solid_valid: boolean;
    solid_count: number;
    volume_mm3: number;
    bbox_mm: number[];
    section_area_mm2: number;
    dim_failed: number;
    major_discrepancies: number;
    minor_discrepancies: number;
    discrepancies: Array<{ view?: string; category?: string; severity?: string; description?: string }>;
    fix_plan?: string;
  }>;
  solid_properties: SolidProperties & {
    solid_count?: number;
    shell_count?: number;
    brep_check_valid?: boolean;
    detected_cyl_diameters_mm?: number[];
  };
}

export interface ConversionSummary {
  id: string;
  project_id: string | null;
  original_filename: string;
  file_extension: string;
  file_size_bytes: number;
  status: ConversionStatus;
  units: Units;
  projection: Projection;
  confidence_score: number | null;
  is_solid_valid: boolean;
  has_preview: boolean;
  error_message: string | null;
  created_at: string;
  updated_at: string;
}

export interface DepictionCandidate {
  candidate_id: string;
  role: string;
  value_mm: number;
  measured_mm: number;
  symbol: string | null;
  residual_mm: number | null;
  margin_mm: number | null;
  exact_scale: boolean;
  status: string;
  hole_count?: number;
  hole_diameter_mm?: number;
}

export interface ConversionDetail extends ConversionSummary {
  preview_url: string | null;
  analysis: {
    source_type: string;
    layers: string[];
    bbox: { min_x: number; min_y: number; max_x: number; max_y: number; width: number; height: number } | null;
    counts: Record<string, number>;
    circle_count: number;
    text_count: number;
    raw_texts: string[];
    multiview: {
      projection: Projection;
      projection_label: string;
      detected_views: Array<{ view_type: string; detection_source: string; label?: string; confidence: number }>;
      view_count: number;
      warnings: string[];
      inconsistencies: string[];
      missing_info: string[];
    };
    extracted_profile?: { vertex_count: number; hole_count: number; aspect_h_over_w: number };
    evidence_guard?: EvidenceGuard;
    catalog_binding?: {
      confirmable_candidates?: DepictionCandidate[];
      confirmed_candidates_applied?: Array<{
        candidate_id: string; role: string; applied: boolean;
        value_mm?: number | null; reason?: string;
      }>;
      remaining_symbols?: string[];
    } | null;
    rotate_deg?: number;
    pdf_info?: {
      page_count: number;
      page_index: number;
      auto_rotated?: boolean;
    };
    missing_dimension_report?: {
      part_type: PartType;
      anchor_mm: number;
      anchor_axis: string;
      mm_per_px: number | null;
      missing_count: number;
      resolution: MissingDimEntry[];
    };
  } | null;
  dimensions: ExtractedDimension[];
  detected_dimensions?: DetectedDimensionItem[];
  dimension_overlay?: DimensionOverlay | null;
  parameters: ParametricModelSpec | null;
  cad_result: CadResult | null;
  report: ValidationReport | null;
  exports: ExportRecord[];
  undo_count?: number;
  redo_count?: number;
  last_history_label?: string | null;
}

export interface DashboardData {
  stats: {
    total_projects: number;
    total_conversions: number;
    completed_conversions: number;
    valid_solids: number;
    total_exports: number;
    average_confidence: number | null;
  };
  recent_projects: Project[];
  recent_conversions: Array<{
    id: string;
    project_id: string | null;
    original_filename: string;
    file_extension: string;
    status: ConversionStatus;
    confidence_score: number | null;
    is_solid_valid: boolean;
    has_preview: boolean;
    preview_url: string | null;
    created_at: string;
  }>;
  recent_exports: ExportRecord[];
}

export interface SystemCapabilities {
  os: string;
  python_version: string;
  supported_input_formats: string[];
  max_upload_mb: number;
  cad_kernel: { available: boolean; engine: string | null; version?: string; error?: string };
  opencv: { available: boolean; version?: string };
  pymupdf: { available: boolean; version?: string };
  ezdxf: { available: boolean; version?: string };
  ocr: { tesseract_available: boolean; tesseract_path: string | null; vector_text_extraction: boolean; note: string };
  dwg_converter: { available: boolean; oda_path: string | null; libredwg_path: string | null; note: string };
  solidworks: { available: boolean; reason: string; path: string | null };
  freecad: { available: boolean; path: string | null };
  export_formats: { step: boolean; iges: boolean; stl: boolean; sldprt: boolean };
  summary?: {
    ocr: boolean;
    dwg_conversion: boolean;
    brep_export: boolean;
    overall_status: 'healthy' | 'degraded' | 'unhealthy';
  };
}

export interface PdfPageInfo {
  page_index: number;
  page_number: number;
  is_scanned: boolean;
  drawing_number: string | null;
  title_hint: string;
  text_snippet: string;
  thumb_url: string;
}

export interface PdfPagesResponse {
  page_count: number;
  inspected_count: number;
  truncated: boolean;
  pages: PdfPageInfo[];
}

export interface PdfBreakdownPartResult {
  page_index: number;
  page_number: number;
  conversion_id: string | null;
  filename: string;
  status: string;
  is_solid_valid: boolean;
  part_type: string | null;
  bbox: { size_x: number; size_y: number; size_z: number } | null;
  error: string | null;
}

export interface PdfBreakdownResponse {
  project_id: string;
  project_name: string;
  total_requested: number;
  succeeded: number;
  failed: number;
  parts: PdfBreakdownPartResult[];
  zip_download_url: string;
}
