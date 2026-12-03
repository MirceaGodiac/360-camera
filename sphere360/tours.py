"""Multi-spot architectural 360° Office Tour store and future-agent manifest generator."""

from __future__ import annotations

import datetime as dt
import io
import json
import math
import re
import shutil
import threading
import uuid
import zipfile
from pathlib import Path
from typing import Any

from sphere360.config import ANGULAR_EXPORT_DIR, TOURS_DIR
from sphere360.models import (
    FloorplanPos,
    SessionInfo,
    TourCreateRequest,
    TourInfo,
    TourLink,
    TourSpot,
    TourSpotCreateRequest,
    TourSpotUpdateRequest,
    TourZone,
    WorldPosMeters,
)
from sphere360.storage import SessionStore


def _now_iso() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")


def _slugify(value: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9_-]+", "_", value.strip().lower()).strip("_")
    return cleaned or f"spot_{uuid.uuid4().hex[:6]}"


def _bearing_deg(x1: float, y1: float, x2: float, y2: float, y_axis_down: bool = True) -> float:
    """Compute clockwise compass bearing in [0, 360) where 0°=North, 90°=East."""
    dx = float(x2) - float(x1)
    dy = (float(y1) - float(y2)) if y_axis_down else (float(y2) - float(y1))
    ang = math.degrees(math.atan2(dx, dy)) % 360.0
    return round(ang, 1)


def _derive_spot_status(session: SessionInfo | None) -> str:
    if session is None:
        return "pending"
    if session.status == "stitching" or session.progress.status == "running":
        return "stitching"
    if session.has_panorama and session.status == "completed":
        return "stitched"
    if session.status == "failed":
        return "failed"
    if len(session.shots) > 0:
        return "captured"
    return "capturing"


def build_office_4_aisles_template(
    tour_id: str = "office_4_aisles_main",
    title: str = "Office Floor — Central Hall + 4 Aisles (24 Offices)",
) -> TourInfo:
    """Create the default 10-node 4-aisle office navigation graph template.

    Layout looking North (0 deg = up Central Hall):
      - South Junction (CH-1): connects to Aisle 1 (Left Front: 1A-1F) & Aisle 2 (Right Front: 2A-2F)
      - North Junction (CH-2): connects to Aisle 3 (Left Back: 3A-3F) & Aisle 4 (Right Back: 4A-4F)
      - Each 6-office aisle gets an Entry spot (near offices A/B/C/D) and a Deep spot (near E/F).
    """
    now = _now_iso()
    zones = [
        TourZone(
            id="central_hall",
            name="Central Hall",
            kind="central_hall",
            side="center",
            offices=[],
        ),
        TourZone(
            id="aisle_1",
            name="Aisle 1 — Left Front",
            kind="aisle",
            side="left",
            offices=["1A", "1B", "1C", "1D", "1E", "1F"],
        ),
        TourZone(
            id="aisle_2",
            name="Aisle 2 — Right Front",
            kind="aisle",
            side="right",
            offices=["2A", "2B", "2C", "2D", "2E", "2F"],
        ),
        TourZone(
            id="aisle_3",
            name="Aisle 3 — Left Back",
            kind="aisle",
            side="left",
            offices=["3A", "3B", "3C", "3D", "3E", "3F"],
        ),
        TourZone(
            id="aisle_4",
            name="Aisle 4 — Right Back",
            kind="aisle",
            side="right",
            offices=["4A", "4B", "4C", "4D", "4E", "4F"],
        ),
    ]

    spots = [
        TourSpot(
            id="central_hall_1",
            code="CH-1",
            label="Central Hall — South Junction",
            zone_id="central_hall",
            role="hall_junction",
            order=1,
            instructions=(
                "Stand in the center of the main hall between Aisle 1 (left) and Aisle 2 (right). "
                "Start Shot 1 facing straight down the Central Hall (Building North), tap Zero Gyro, then spin 360°."
            ),
            nearby_offices=["1A", "1B", "2A", "2B"],
            floorplan_pos=FloorplanPos(x=0.50, y=0.72),
            world_pos_m=WorldPosMeters(x=0.0, y=0.0, z=1.35),
            links=[
                TourLink(to_spot_id="aisle_1_entry", bearing_deg=270.0, distance_m=4.2, label="Into Aisle 1 (Left)"),
                TourLink(to_spot_id="aisle_2_entry", bearing_deg=90.0, distance_m=4.2, label="Into Aisle 2 (Right)"),
                TourLink(to_spot_id="central_hall_2", bearing_deg=0.0, distance_m=8.0, label="Down Central Hall"),
            ],
        ),
        TourSpot(
            id="aisle_1_entry",
            code="A1-1",
            label="Aisle 1 — Entry (Offices 1A–1D)",
            zone_id="aisle_1",
            role="aisle_entry",
            order=2,
            instructions=(
                "Walk halfway down the Left-Front aisle (~4m) beside the first four office doors (1A–1D). "
                "Keep the phone parallel to Central Hall North for Shot 1 + Zero Gyro so hotspot bearings stay exact."
            ),
            nearby_offices=["1A", "1B", "1C", "1D"],
            floorplan_pos=FloorplanPos(x=0.31, y=0.72),
            world_pos_m=WorldPosMeters(x=-4.2, y=0.0, z=1.35),
            links=[
                TourLink(to_spot_id="central_hall_1", bearing_deg=90.0, distance_m=4.2, label="Back to Central Hall"),
                TourLink(to_spot_id="aisle_1_deep", bearing_deg=270.0, distance_m=4.2, label="Deeper into Aisle 1"),
            ],
        ),
        TourSpot(
            id="aisle_1_deep",
            code="A1-2",
            label="Aisle 1 — Deep (Offices 1C–1F)",
            zone_id="aisle_1",
            role="aisle_deep",
            order=3,
            instructions=(
                "Stand near the far end of Aisle 1 between offices 1C–1F (about 1.5m before the end wall). "
                "Face Building North for Shot 1 + Zero Gyro, holding the S22 at eye/chest pivot height."
            ),
            nearby_offices=["1C", "1D", "1E", "1F"],
            floorplan_pos=FloorplanPos(x=0.14, y=0.72),
            world_pos_m=WorldPosMeters(x=-8.4, y=0.0, z=1.35),
            links=[
                TourLink(to_spot_id="aisle_1_entry", bearing_deg=90.0, distance_m=4.2, label="Back toward Hall"),
            ],
        ),
        TourSpot(
            id="aisle_2_entry",
            code="A2-1",
            label="Aisle 2 — Entry (Offices 2A–2D)",
            zone_id="aisle_2",
            role="aisle_entry",
            order=4,
            instructions=(
                "Step into the Right-Front aisle (~4m from Central Hall) between offices 2A–2D. "
                "Face Building North for Shot 1 + Zero Gyro before spinning."
            ),
            nearby_offices=["2A", "2B", "2C", "2D"],
            floorplan_pos=FloorplanPos(x=0.69, y=0.72),
            world_pos_m=WorldPosMeters(x=4.2, y=0.0, z=1.35),
            links=[
                TourLink(to_spot_id="central_hall_1", bearing_deg=270.0, distance_m=4.2, label="Back to Central Hall"),
                TourLink(to_spot_id="aisle_2_deep", bearing_deg=90.0, distance_m=4.2, label="Deeper into Aisle 2"),
            ],
        ),
        TourSpot(
            id="aisle_2_deep",
            code="A2-2",
            label="Aisle 2 — Deep (Offices 2C–2F)",
            zone_id="aisle_2",
            role="aisle_deep",
            order=5,
            instructions=(
                "Stand near the end of Aisle 2 between offices 2C–2F with clear sight back to A2-1. "
                "Face Building North for Shot 1 + Zero Gyro."
            ),
            nearby_offices=["2C", "2D", "2E", "2F"],
            floorplan_pos=FloorplanPos(x=0.86, y=0.72),
            world_pos_m=WorldPosMeters(x=8.4, y=0.0, z=1.35),
            links=[
                TourLink(to_spot_id="aisle_2_entry", bearing_deg=270.0, distance_m=4.2, label="Back toward Hall"),
            ],
        ),
        TourSpot(
            id="central_hall_2",
            code="CH-2",
            label="Central Hall — North Junction",
            zone_id="central_hall",
            role="hall_junction",
            order=6,
            instructions=(
                "Walk further down the Central Hall to the intersection with Aisle 3 (left) and Aisle 4 (right). "
                "Face straight up the Central Hall (North) for Shot 1 + Zero Gyro."
            ),
            nearby_offices=["3A", "3B", "4A", "4B"],
            floorplan_pos=FloorplanPos(x=0.50, y=0.28),
            world_pos_m=WorldPosMeters(x=0.0, y=8.0, z=1.35),
            links=[
                TourLink(to_spot_id="central_hall_1", bearing_deg=180.0, distance_m=8.0, label="Back to South Hall"),
                TourLink(to_spot_id="aisle_3_entry", bearing_deg=270.0, distance_m=4.2, label="Into Aisle 3 (Left)"),
                TourLink(to_spot_id="aisle_4_entry", bearing_deg=90.0, distance_m=4.2, label="Into Aisle 4 (Right)"),
            ],
        ),
        TourSpot(
            id="aisle_3_entry",
            code="A3-1",
            label="Aisle 3 — Entry (Offices 3A–3D)",
            zone_id="aisle_3",
            role="aisle_entry",
            order=7,
            instructions=(
                "Step into the Left-Back aisle (~4m from CH-2) centered between offices 3A–3D. "
                "Face Building North for Shot 1 + Zero Gyro."
            ),
            nearby_offices=["3A", "3B", "3C", "3D"],
            floorplan_pos=FloorplanPos(x=0.31, y=0.28),
            world_pos_m=WorldPosMeters(x=-4.2, y=8.0, z=1.35),
            links=[
                TourLink(to_spot_id="central_hall_2", bearing_deg=90.0, distance_m=4.2, label="Back to North Hall"),
                TourLink(to_spot_id="aisle_3_deep", bearing_deg=270.0, distance_m=4.2, label="Deeper into Aisle 3"),
            ],
        ),
        TourSpot(
            id="aisle_3_deep",
            code="A3-2",
            label="Aisle 3 — Deep (Offices 3C–3F)",
            zone_id="aisle_3",
            role="aisle_deep",
            order=8,
            instructions=(
                "Stand near the end of Aisle 3 between offices 3C–3F with clear sight back toward A3-1. "
                "Face Building North for Shot 1 + Zero Gyro."
            ),
            nearby_offices=["3C", "3D", "3E", "3F"],
            floorplan_pos=FloorplanPos(x=0.14, y=0.28),
            world_pos_m=WorldPosMeters(x=-8.4, y=8.0, z=1.35),
            links=[
                TourLink(to_spot_id="aisle_3_entry", bearing_deg=90.0, distance_m=4.2, label="Back toward Hall"),
            ],
        ),
        TourSpot(
            id="aisle_4_entry",
            code="A4-1",
            label="Aisle 4 — Entry (Offices 4A–4D)",
            zone_id="aisle_4",
            role="aisle_entry",
            order=9,
            instructions=(
                "Step into the Right-Back aisle (~4m from CH-2) centered between offices 4A–4D. "
                "Face Building North for Shot 1 + Zero Gyro."
            ),
            nearby_offices=["4A", "4B", "4C", "4D"],
            floorplan_pos=FloorplanPos(x=0.69, y=0.28),
            world_pos_m=WorldPosMeters(x=4.2, y=8.0, z=1.35),
            links=[
                TourLink(to_spot_id="central_hall_2", bearing_deg=270.0, distance_m=4.2, label="Back to North Hall"),
                TourLink(to_spot_id="aisle_4_deep", bearing_deg=90.0, distance_m=4.2, label="Deeper into Aisle 4"),
            ],
        ),
        TourSpot(
            id="aisle_4_deep",
            code="A4-2",
            label="Aisle 4 — Deep (Offices 4C–4F)",
            zone_id="aisle_4",
            role="aisle_deep",
            order=10,
            instructions=(
                "Stand near the far end of Aisle 4 between offices 4C–4F. "
                "Face Building North for Shot 1 + Zero Gyro before completing the final spin."
            ),
            nearby_offices=["4C", "4D", "4E", "4F"],
            floorplan_pos=FloorplanPos(x=0.86, y=0.28),
            world_pos_m=WorldPosMeters(x=8.4, y=8.0, z=1.35),
            links=[
                TourLink(to_spot_id="aisle_4_entry", bearing_deg=270.0, distance_m=4.2, label="Back toward Hall"),
            ],
        ),
    ]

    return TourInfo(
        id=tour_id,
        title=title,
        template_id="office_4_aisles",
        description="Central Hall (2 junctions) + 4 branching 6-office aisles (2 stops per aisle = 10 linked 360° nodes).",
        created_at=now,
        updated_at=now,
        zones=zones,
        spots=spots,
    )


class TourStore:
    """Thread-safe filesystem manager for architectural 360° tours under `data/tours`."""

    def __init__(self, tours_dir: Path = TOURS_DIR) -> None:
        self.tours_dir = Path(tours_dir)
        self.tours_dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()

    def tour_dir(self, tour_id: str) -> Path:
        safe_id = "".join(c for c in tour_id if c.isalnum() or c in ("-", "_"))
        if not safe_id or safe_id != tour_id:
            raise ValueError(f"Invalid tour id: {tour_id!r}")
        return self.tours_dir / safe_id

    def _meta_path(self, tour_id: str) -> Path:
        return self.tour_dir(tour_id) / "tour.json"

    def _save_locked(self, tour: TourInfo) -> TourInfo:
        tdir = self.tour_dir(tour.id)
        tdir.mkdir(parents=True, exist_ok=True)
        tour.updated_at = _now_iso()
        self._meta_path(tour.id).write_text(tour.model_dump_json(indent=2), encoding="utf-8")
        return tour

    def ensure_default_tour(self, default_id: str = "office_4_aisles_main") -> TourInfo:
        with self._lock:
            existing = self.list_tours()
            if existing:
                return existing[0]
            tour = build_office_4_aisles_template(tour_id=default_id)
            return self._save_locked(tour)

    def list_tours(self) -> list[TourInfo]:
        with self._lock:
            tours: list[TourInfo] = []
            if not self.tours_dir.exists():
                return tours
            for entry in self.tours_dir.iterdir():
                if entry.is_dir() and (entry / "tour.json").exists():
                    t = self.get_tour(entry.name)
                    if t is not None:
                        tours.append(t)
            tours.sort(key=lambda t: t.created_at)
            return tours

    def get_tour(self, tour_id: str) -> TourInfo | None:
        with self._lock:
            try:
                mpath = self._meta_path(tour_id)
            except ValueError:
                return None
            if not mpath.exists():
                return None
            data = json.loads(mpath.read_text(encoding="utf-8"))
            return TourInfo.model_validate(data)

    def create_tour(self, req: TourCreateRequest) -> TourInfo:
        with self._lock:
            tid = f"tour_{uuid.uuid4().hex[:8]}"
            title = req.title.strip() or "Office 4-Aisle Tour"
            tour = build_office_4_aisles_template(tour_id=tid, title=title)
            return self._save_locked(tour)

    def delete_tour(self, tour_id: str) -> bool:
        with self._lock:
            try:
                tdir = self.tour_dir(tour_id)
            except ValueError:
                return False
            if not tdir.exists():
                return False
            shutil.rmtree(tdir, ignore_errors=True)
            return True

    def update_spot(self, tour_id: str, spot_id: str, req: TourSpotUpdateRequest) -> TourInfo | None:
        with self._lock:
            tour = self.get_tour(tour_id)
            if tour is None:
                return None
            target = next((s for s in tour.spots if s.id == spot_id), None)
            if target is None:
                return None

            if req.label is not None and req.label.strip():
                target.label = req.label.strip()
            if req.notes is not None:
                target.notes = req.notes
            if req.instructions is not None:
                target.instructions = req.instructions
            if req.nearby_offices is not None:
                target.nearby_offices = [o.strip() for o in req.nearby_offices if o.strip()]
            if req.north_offset_deg is not None:
                target.north_offset_deg = float(req.north_offset_deg) % 360.0
            if req.unlink_session:
                target.session_id = None
            elif req.session_id is not None:
                target.session_id = req.session_id

            return self._save_locked(tour)

    def add_spot(self, tour_id: str, req: TourSpotCreateRequest) -> TourInfo | None:
        with self._lock:
            tour = self.get_tour(tour_id)
            if tour is None:
                return None

            base_id = _slugify(req.code or req.label)
            spot_id = base_id
            used_ids = {s.id for s in tour.spots}
            suffix = 2
            while spot_id in used_ids:
                spot_id = f"{base_id}_{suffix}"
                suffix += 1

            px = min(0.95, max(0.05, float(req.x)))
            py = min(0.95, max(0.05, float(req.y)))
            # Derive metric estimate from floorplan coords when explicit world coords stay at (0, 0)
            wx = float(req.world_x_m)
            wy = float(req.world_y_m)
            if wx == 0.0 and wy == 0.0:
                wx = round((px - 0.50) * 23.3, 2)
                wy = round((0.72 - py) * 18.2, 2)

            spot_map = {s.id: s for s in tour.spots}
            new_links: list[TourLink] = []
            for nb_id in req.connect_to:
                nb = spot_map.get(nb_id)
                if nb is None or nb_id == spot_id:
                    continue
                fwd = _bearing_deg(px, py, nb.floorplan_pos.x, nb.floorplan_pos.y, y_axis_down=True)
                rev = _bearing_deg(nb.floorplan_pos.x, nb.floorplan_pos.y, px, py, y_axis_down=True)
                dist_m = round(
                    max(1.5, math.hypot(nb.world_pos_m.x - wx, nb.world_pos_m.y - wy)),
                    2,
                )
                new_links.append(TourLink(to_spot_id=nb_id, bearing_deg=fwd, distance_m=dist_m, label=nb.label))
                if not any(lnk.to_spot_id == spot_id for lnk in nb.links):
                    nb.links.append(TourLink(to_spot_id=spot_id, bearing_deg=rev, distance_m=dist_m, label=req.label))

            next_order = max((s.order for s in tour.spots), default=0) + 1
            new_spot = TourSpot(
                id=spot_id,
                code=req.code.strip() or f"S-{next_order}",
                label=req.label.strip() or f"Spot {next_order}",
                zone_id=req.zone_id,
                role="custom",
                order=next_order,
                instructions=req.instructions.strip() or "Stand centered at this spot, align Shot 1 North + Zero Gyro, then spin 360°.",
                nearby_offices=[o.strip() for o in req.nearby_offices if o.strip()],
                floorplan_pos=FloorplanPos(x=px, y=py),
                world_pos_m=WorldPosMeters(x=wx, y=wy, z=1.35),
                links=new_links,
            )
            tour.spots.append(new_spot)
            return self._save_locked(tour)

    def build_agent_manifest(self, tour: TourInfo, session_store: SessionStore) -> dict[str, Any]:
        """Build a self-describing spatial graph manifest for downstream 3D tour / WebXR apps."""
        sessions_by_id: dict[str, SessionInfo] = {s.id: s for s in session_store.list_sessions()}
        nodes: list[dict[str, Any]] = []
        captured_count = 0
        stitched_count = 0
        next_recommended_spot_id: str | None = None

        sorted_spots = sorted(tour.spots, key=lambda s: s.order)
        for spot in sorted_spots:
            session = sessions_by_id.get(spot.session_id) if spot.session_id else None
            if spot.session_id and session is None:
                status = "pending"
            else:
                status = _derive_spot_status(session)

            if status in ("captured", "stitching", "stitched"):
                captured_count += 1
            if status == "stitched":
                stitched_count += 1
            if next_recommended_spot_id is None and status in ("pending", "capturing", "failed"):
                next_recommended_spot_id = spot.id

            assets: dict[str, Any] = {
                "panorama_file": None,
                "preview_file": None,
                "seams_file": None,
                "panorama_api_url": None,
                "preview_api_url": None,
                "width": None,
                "height": None,
            }
            diag_payload: dict[str, Any] | None = None

            if session is not None:
                sdir = session_store.session_dir(session.id)
                pano_path = sdir / "outputs" / "panorama.jpg"
                prev_path = sdir / "outputs" / "preview.jpg"
                seams_path = sdir / "outputs" / "seams_overlay.jpg"
                if pano_path.exists():
                    assets["panorama_file"] = f"panoramas/{spot.id}.jpg"
                    assets["panorama_api_url"] = f"/api/sessions/{session.id}/panorama.jpg"
                if prev_path.exists():
                    assets["preview_file"] = f"previews/{spot.id}_preview.jpg"
                    assets["preview_api_url"] = f"/api/sessions/{session.id}/preview.jpg"
                if seams_path.exists():
                    assets["seams_file"] = f"sessions/{session.id}/outputs/seams_overlay.jpg"
                if session.diagnostics is not None:
                    assets["width"] = session.diagnostics.output_width
                    assets["height"] = session.diagnostics.output_height
                    diag_payload = {
                        "rms_reproj_deg": session.diagnostics.rms_reproj_deg,
                        "rms_reproj_px": session.diagnostics.rms_reproj_px,
                        "fov_h_deg": session.diagnostics.fov_h_deg,
                        "wrap_seam_delta": session.diagnostics.wrap_seam_delta,
                        "interior_seam_delta": session.diagnostics.interior_seam_delta,
                        "coverage_pct": session.diagnostics.coverage_pct,
                        "has_360_loop": session.diagnostics.has_360_loop,
                        "used_gpu": session.diagnostics.used_gpu,
                    }

            nodes.append(
                {
                    "spot_id": spot.id,
                    "code": spot.code,
                    "label": spot.label,
                    "zone_id": spot.zone_id,
                    "role": spot.role,
                    "order": spot.order,
                    "status": status,
                    "instructions": spot.instructions,
                    "nearby_offices": list(spot.nearby_offices),
                    "notes": spot.notes,
                    "floorplan_pos": spot.floorplan_pos.model_dump(),
                    "world_pos_m": spot.world_pos_m.model_dump(),
                    "recommended_facing_deg": spot.recommended_facing_deg,
                    "north_offset_deg": spot.north_offset_deg,
                    "session_id": session.id if session else spot.session_id,
                    "plan_id": session.plan_id if session else "swivel_16",
                    "shot_count": len(session.shots) if session else 0,
                    "progress": session.progress.model_dump() if session else None,
                    "assets": assets,
                    "diagnostics": diag_payload,
                    "links": [lnk.model_dump() for lnk in spot.links],
                }
            )

        return {
            "schema_version": "sphere360.tour.v1",
            "generated_at": _now_iso(),
            "tour_id": tour.id,
            "title": tour.title,
            "template_id": tour.template_id,
            "description": tour.description,
            "coordinate_system": {
                "world_units": "meters",
                "floorplan_origin": "top-left (x in [0,1] West->East, y in [0,1] North->South)",
                "bearing_convention": "0 deg = North (+Y world, up Central Hall), 90 deg = East (+X), 180 deg = South, 270 deg = West",
                "equirectangular_yaw_formula": "pano_yaw_deg = (link.bearing_deg - node.north_offset_deg + 360) % 360; panorama horizontal u = 0.5 corresponds to pano_yaw_deg = 0",
                "gpano_xmp": "All panoramas embed Google Photo Sphere GPano XMP metadata.",
            },
            "summary": {
                "total_spots": len(nodes),
                "captured_spots": captured_count,
                "stitched_spots": stitched_count,
                "next_recommended_spot_id": next_recommended_spot_id,
            },
            "zones": [z.model_dump() for z in tour.zones],
            "nodes": nodes,
        }

    def sync_manifest_files(self, tour_id: str, session_store: SessionStore) -> dict[str, Any] | None:
        with self._lock:
            tour = self.get_tour(tour_id)
            if tour is None:
                return None
            manifest = self.build_agent_manifest(tour, session_store)
            tdir = self.tour_dir(tour_id)
            tdir.mkdir(parents=True, exist_ok=True)
            (tdir / "tour_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
            (tdir / "README_FOR_AGENT.md").write_text(self._render_agent_readme(manifest), encoding="utf-8")
            return manifest

    def _render_agent_readme(self, manifest: dict[str, Any]) -> str:
        lines = [
            f"# {manifest['title']} (`{manifest['tour_id']}`)",
            "",
            "This bundle was generated by **SphereSpin 360** for drop-in integration into any 360° virtual tour viewer (Three.js / Pannellum / Marzipano / WebXR).",
            "",
            "## Coordinate & Hotspot Math",
            "- `tour_manifest.json` follows schema `sphere360.tour.v1`.",
            "- Every equirectangular panorama is `2:1` JPEG with embedded `GPano` XMP metadata.",
            "- **Center of each panorama (`u = 0.5`) = Shot 1 facing direction (Building North ↑ down Central Hall)**.",
            "- To place a clickable floor/wall navigation arrow from `node` along `link`:",
            "  ```js",
            "  const hotspotYawDeg = (link.bearing_deg - node.north_offset_deg + 360) % 360;",
            "  ```",
            "- Walk graph links are reciprocal between adjacent hallway junctions and aisles.",
            "",
            "## Capture Nodes",
            "",
            "| Order | Code | spot_id | Label | Nearby Offices | Status | Shots | Panorama Asset |",
            "|---:|---|---|---|---|---|---:|---|",
        ]
        for n in manifest["nodes"]:
            pano = n["assets"]["panorama_file"] or "—"
            offices = ", ".join(n["nearby_offices"]) or "Hallway"
            lines.append(
                f"| {n['order']} | `{n['code']}` | `{n['spot_id']}` | {n['label']} | {offices} | {n['status']} | {n['shot_count']} | `{pano}` |"
            )
        lines.append("")
        lines.extend(
            [
                "## Drop-in Angular Component (`angular-office-walker/`)",
                "- This bundle includes a ready-to-use Angular 15–20+ Standalone Component inside `angular-office-walker/` (`<app-office-walker>`).",
                "- Copy `angular-office-walker/` into your Angular app (e.g. `src/app/office-walker/`) and copy `tour_manifest.json`, `panoramas/`, and `previews/` into `assets/office-tour/` (see `angular-office-walker/README.md`).",
                "",
            ]
        )
        return "\n".join(lines)

    def export_bundle_zip(
        self,
        tour_id: str,
        session_store: SessionStore,
        roll_north: bool = False,
    ) -> bytes | None:
        manifest = self.sync_manifest_files(tour_id, session_store)
        if manifest is None:
            return None

        export_manifest = json.loads(json.dumps(manifest))
        if roll_north:
            from sphere360.stitcher.tour_align import roll_equirectangular_to_north

            export_manifest["north_aligned_pixels"] = True
            for node in export_manifest["nodes"]:
                node["original_north_offset_deg"] = node.get("north_offset_deg", 0.0)
                node["north_offset_deg"] = 0.0

        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_STORED) as zf:
            zf.writestr("tour_manifest.json", json.dumps(export_manifest, indent=2).encode("utf-8"))
            zf.writestr("README_FOR_AGENT.md", self._render_agent_readme(export_manifest).encode("utf-8"))

            if ANGULAR_EXPORT_DIR.exists():
                for ng_file in sorted(ANGULAR_EXPORT_DIR.iterdir()):
                    if ng_file.is_file():
                        zf.write(ng_file, arcname=f"angular-office-walker/{ng_file.name}")

            for idx, node in enumerate(manifest["nodes"]):
                sid = node.get("session_id")
                if not sid:
                    continue
                try:
                    sdir = session_store.session_dir(sid)
                except ValueError:
                    continue
                offset = float(node.get("north_offset_deg", 0.0) or 0.0)
                pano_path = sdir / "outputs" / "panorama.jpg"
                prev_path = sdir / "outputs" / "preview.jpg"
                if pano_path.exists() and node["assets"]["panorama_file"]:
                    if roll_north and (offset % 360.0) > 1e-4:
                        rolled = roll_equirectangular_to_north(pano_path.read_bytes(), offset)
                        zf.writestr(node["assets"]["panorama_file"], rolled)
                    else:
                        zf.write(pano_path, arcname=node["assets"]["panorama_file"])
                if prev_path.exists() and node["assets"]["preview_file"]:
                    if roll_north and (offset % 360.0) > 1e-4:
                        rolled_prev = roll_equirectangular_to_north(prev_path.read_bytes(), offset)
                        zf.writestr(node["assets"]["preview_file"], rolled_prev)
                    else:
                        zf.write(prev_path, arcname=node["assets"]["preview_file"])
        return buf.getvalue()
