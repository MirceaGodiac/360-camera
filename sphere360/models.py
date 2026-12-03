"""Pydantic data models for sessions, shots, stitch configuration, and diagnostics."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class CaptureTarget(BaseModel):
    index: int
    yaw: float
    pitch: float
    ring: int = 0
    label: str = ""


class ShotMeta(BaseModel):
    index: int | None = None
    target_index: int | None = None
    yaw: float | None = None
    pitch: float | None = None
    roll: float | None = None
    fov_h_deg: float | None = None
    focal_35mm: float | None = None
    has_gyro: bool = False
    timestamp_ms: int | None = None
    width: int | None = None
    height: int | None = None


class ShotRecord(BaseModel):
    id: str
    index: int
    filename: str
    thumb_filename: str
    width: int
    height: int
    meta: ShotMeta = Field(default_factory=ShotMeta)
    created_at: str


class StitchConfig(BaseModel):
    quality: Literal["fast", "high", "ultra", "master"] = "ultra"
    engine: Literal["sphere-pro", "opencv-stitcher", "hugin"] = "sphere-pro"
    polar_fill: Literal["smooth", "raw"] = "smooth"
    seam_method: Literal["graphcut", "dp", "voronoi"] = "graphcut"
    vignette_compensate: bool = True
    horizon_lock: bool = True
    parallax_refine: bool = True
    optical_flow_seams: bool = True
    bottom_trim_pct: float = Field(default=6.0, ge=0.0, le=20.0)
    sharpen: float = Field(default=0.25, ge=0.0, le=1.0)
    num_bands: int = Field(default=6, ge=2, le=8)


class StitchProgress(BaseModel):
    status: Literal["idle", "running", "completed", "failed"] = "idle"
    stage: str = "idle"
    percent: int = 0
    message: str = ""
    updated_at: str = ""


class StitchDiagnostics(BaseModel):
    engine: str
    quality: str
    output_width: int
    output_height: int
    num_shots: int
    aligned_shots: int
    matched_pairs: int
    inlier_matches_total: int
    rms_reproj_deg: float
    rms_reproj_px: float
    focal_px_full: float
    fov_h_deg: float
    k1: float
    k2: float = 0.0
    has_360_loop: bool
    wrap_seam_delta: float
    interior_seam_delta: float
    coverage_pct: float
    parallax_refined: bool = False
    optical_flow_applied: bool = False
    used_gpu: bool = False
    gpu_name: str = ""
    exposure_gains_bgr: list[list[float]] = Field(default_factory=list)
    stage_timings_s: dict[str, float] = Field(default_factory=dict)
    total_time_s: float = 0.0
    used_gyro: bool = False
    warnings: list[str] = Field(default_factory=list)
    created_at: str = ""


class SessionCreateRequest(BaseModel):
    title: str = "Untitled 360° Session"
    plan_id: str = "swivel_12"
    tour_id: str | None = None
    spot_id: str | None = None
    spot_code: str | None = None
    spot_label: str | None = None


class SessionInfo(BaseModel):
    id: str
    title: str
    plan_id: str = "swivel_12"
    tour_id: str | None = None
    spot_id: str | None = None
    spot_code: str | None = None
    spot_label: str | None = None
    status: Literal["capturing", "stitching", "completed", "failed"] = "capturing"
    created_at: str
    updated_at: str
    shots: list[ShotRecord] = Field(default_factory=list)
    progress: StitchProgress = Field(default_factory=StitchProgress)
    has_panorama: bool = False
    has_preview: bool = False
    has_seams_overlay: bool = False
    diagnostics: StitchDiagnostics | None = None


class TourLink(BaseModel):
    to_spot_id: str
    bearing_deg: float
    distance_m: float = 4.0
    label: str = ""


class FloorplanPos(BaseModel):
    x: float
    y: float


class WorldPosMeters(BaseModel):
    x: float
    y: float
    z: float = 1.35


class TourZone(BaseModel):
    id: str
    name: str
    kind: Literal["central_hall", "aisle"] = "aisle"
    side: Literal["center", "left", "right"] = "center"
    offices: list[str] = Field(default_factory=list)


class TourSpot(BaseModel):
    id: str
    code: str
    label: str
    zone_id: str
    role: Literal["hall_junction", "aisle_entry", "aisle_deep", "custom"] = "custom"
    order: int = 1
    instructions: str = ""
    nearby_offices: list[str] = Field(default_factory=list)
    floorplan_pos: FloorplanPos
    world_pos_m: WorldPosMeters = Field(default_factory=lambda: WorldPosMeters(x=0.0, y=0.0, z=1.35))
    recommended_facing_deg: float = 0.0
    north_offset_deg: float = 0.0
    notes: str = ""
    session_id: str | None = None
    links: list[TourLink] = Field(default_factory=list)


class TourInfo(BaseModel):
    id: str
    title: str
    template_id: str = "office_4_aisles"
    description: str = ""
    created_at: str
    updated_at: str
    north_convention: str = (
        "Shot 1 yaw=0 deg in every session faces Building North (up Central Hall). "
        "Equirectangular center u=0.5 corresponds to camera North."
    )
    zones: list[TourZone] = Field(default_factory=list)
    spots: list[TourSpot] = Field(default_factory=list)


class TourCreateRequest(BaseModel):
    title: str = "Office 4-Aisle Tour"
    template_id: str = "office_4_aisles"


class TourSpotUpdateRequest(BaseModel):
    label: str | None = None
    notes: str | None = None
    instructions: str | None = None
    nearby_offices: list[str] | None = None
    north_offset_deg: float | None = None
    session_id: str | None = None
    unlink_session: bool = False


class TourSpotCreateRequest(BaseModel):
    code: str
    label: str
    zone_id: str = "central_hall"
    instructions: str = ""
    nearby_offices: list[str] = Field(default_factory=list)
    x: float = 0.5
    y: float = 0.5
    world_x_m: float = 0.0
    world_y_m: float = 0.0
    connect_to: list[str] = Field(default_factory=list)


class TourStartSessionRequest(BaseModel):
    plan_id: str = "swivel_16"
    force_new: bool = False


class TourAutoAlignRequest(BaseModel):
    anchor_spot_id: str | None = None
    anchor_north_offset_deg: float | None = None
    snap_manhattan: bool = True
