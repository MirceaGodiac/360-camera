/**
 * Strongly typed models for SphereSpin 360 tour manifests (`sphere360.tour.v1`)
 * and the browser 3D Street View Walker engine.
 */

export interface FloorplanPos {
  x: number;
  y: number;
}

export interface WorldPosMeters {
  x: number;
  y: number;
  z: number;
}

export interface OfficeTourLink {
  to_spot_id: string;
  bearing_deg: number;
  distance_m: number;
  label: string;
}

export interface OfficeTourAssets {
  panorama_file: string | null;
  preview_file: string | null;
  seams_file?: string | null;
  panorama_api_url: string | null;
  preview_api_url: string | null;
  width: number | null;
  height: number | null;
}

export interface OfficeTourDiagnostics {
  rms_reproj_deg?: number;
  rms_reproj_px?: number;
  fov_h_deg?: number;
  wrap_seam_delta?: number;
  interior_seam_delta?: number;
  coverage_pct?: number;
  has_360_loop?: boolean;
  used_gpu?: boolean;
}

export interface OfficeTourNode {
  spot_id: string;
  code: string;
  label: string;
  zone_id: string;
  role: string;
  order: number;
  status: 'pending' | 'capturing' | 'captured' | 'stitching' | 'stitched' | 'failed';
  instructions: string;
  nearby_offices: string[];
  notes: string;
  floorplan_pos: FloorplanPos;
  world_pos_m: WorldPosMeters;
  recommended_facing_deg: number;
  north_offset_deg: number;
  original_north_offset_deg?: number;
  session_id: string | null;
  plan_id: string;
  shot_count: number;
  assets: OfficeTourAssets;
  diagnostics: OfficeTourDiagnostics | null;
  links: OfficeTourLink[];
}

export interface OfficeTourZone {
  id: string;
  name: string;
  kind: 'central_hall' | 'aisle' | string;
  side: 'center' | 'left' | 'right' | string;
  offices: string[];
}

export interface OfficeTourSummary {
  total_spots: number;
  captured_spots: number;
  stitched_spots: number;
  next_recommended_spot_id: string | null;
}

export interface OfficeTourCoordinateSystem {
  world_units: string;
  floorplan_origin: string;
  bearing_convention: string;
  equirectangular_yaw_formula: string;
  gpano_xmp?: string;
}

export interface OfficeTourManifest {
  schema_version: string;
  generated_at: string;
  tour_id: string;
  title: string;
  template_id: string;
  description: string;
  north_aligned_pixels?: boolean;
  coordinate_system: OfficeTourCoordinateSystem;
  summary: OfficeTourSummary;
  zones: OfficeTourZone[];
  nodes: OfficeTourNode[];
}

export interface WalkerCameraState {
  spotId: string | null;
  worldYawDeg: number;
  pitchDeg: number;
  fovDeg: number;
}

export interface ProjectedScreenPoint {
  visible: boolean;
  x: number;
  y: number;
  depth: number;
}

export interface WorldRayHit {
  x: number;
  y: number;
  z: number;
  bearingDeg: number;
  pitchDeg: number;
}

export interface FovConeState {
  spotId: string;
  worldYawDeg: number;
  fovDeg: number;
}

export interface StreetViewEngineOptions {
  worldYawDeg?: number;
  pitchDeg?: number;
  fovDeg?: number;
  onCameraChange?: (camera: WalkerCameraState) => void;
}

export interface NodeLoadPayload {
  previewUrl: string;
  fullUrl?: string | null;
  northOffsetDeg?: number;
}

export interface WalkTransitionPayload extends NodeLoadPayload {
  walkBearingDeg: number;
  durationMs?: number;
}
