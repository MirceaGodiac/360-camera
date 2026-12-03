"""Tests for 4-aisle office tour templates, APIs, walk-graph bearings, and future-agent manifests."""

from __future__ import annotations

import io
import json
import subprocess
import time
import zipfile
from pathlib import Path

from sphere360.config import ANGULAR_EXPORT_DIR

import cv2
import numpy as np
from fastapi.testclient import TestClient

from sphere360.server import create_app
from sphere360.storage import SessionStore


def _opposite_angle_diff(a: float, b: float) -> float:
    return abs(((a - b - 180.0 + 180.0) % 360.0) - 180.0)


def test_default_4_aisle_topology_and_reciprocal_bearings(tmp_path: Path) -> None:
    store = SessionStore(tmp_path / "sessions")
    app = create_app(store=store, certs_dir=tmp_path / "certs")
    client = TestClient(app)

    sys_data = client.get("/api/system").json()
    default_id = sys_data["default_tour_id"]
    assert default_id == "office_4_aisles_main"

    tours = client.get("/api/tours").json()
    assert len(tours) == 1
    m = tours[0]

    assert m["schema_version"] == "sphere360.tour.v1"
    assert len(m["zones"]) == 5
    aisles = [z for z in m["zones"] if z["kind"] == "aisle"]
    assert len(aisles) == 4
    total_offices = sum(len(z["offices"]) for z in aisles)
    assert total_offices == 24

    nodes = m["nodes"]
    assert len(nodes) == 10
    node_map = {n["spot_id"]: n for n in nodes}

    # Verify reciprocal walk-graph edges and opposite compass bearings
    for n in nodes:
        for lnk in n["links"]:
            nb = node_map[lnk["to_spot_id"]]
            rev = next((x for x in nb["links"] if x["to_spot_id"] == n["spot_id"]), None)
            assert rev is not None, f"Missing reciprocal link {nb['spot_id']} -> {n['spot_id']}"
            assert _opposite_angle_diff(lnk["bearing_deg"], rev["bearing_deg"]) < 0.5


def test_spot_sessions_metadata_linking_bundle_and_stitch_all(tmp_path: Path) -> None:
    store = SessionStore(tmp_path / "sessions")
    app = create_app(store=store, certs_dir=tmp_path / "certs")
    client = TestClient(app)

    tour_id = "office_4_aisles_main"

    # 1. Start session at CH-1 and verify reverse tags + reuse
    r1 = client.post(f"/api/tours/{tour_id}/spots/central_hall_1/start-session", json={"plan_id": "swivel_16"})
    assert r1.status_code == 200
    d1 = r1.json()
    sess_id = d1["session"]["id"]
    assert d1["session"]["tour_id"] == tour_id
    assert d1["session"]["spot_id"] == "central_hall_1"
    assert d1["session"]["spot_code"] == "CH-1"

    # Second call without force_new returns the same active session
    r2 = client.post(f"/api/tours/{tour_id}/spots/central_hall_1/start-session", json={"plan_id": "swivel_16"})
    assert r2.status_code == 200
    assert r2.json()["session"]["id"] == sess_id

    # 2. Update label, notes, and north_offset_deg
    patch = client.patch(
        f"/api/tours/{tour_id}/spots/aisle_1_entry",
        json={
            "label": "Aisle 1 — Engineering Bay (1A-1D)",
            "notes": "Coffee bar on right corner",
            "north_offset_deg": 4.5,
        },
    )
    assert patch.status_code == 200
    a1_node = next(n for n in patch.json()["nodes"] if n["spot_id"] == "aisle_1_entry")
    assert a1_node["label"] == "Aisle 1 — Engineering Bay (1A-1D)"
    assert a1_node["notes"] == "Coffee bar on right corner"
    assert a1_node["north_offset_deg"] == 4.5

    # 3. Add a custom spot connected to central_hall_2 and verify reciprocal bearing math
    add_resp = client.post(
        f"/api/tours/{tour_id}/spots",
        json={
            "code": "CH-3",
            "label": "North Balcony",
            "zone_id": "central_hall",
            "x": 0.50,
            "y": 0.12,
            "connect_to": ["central_hall_2"],
        },
    )
    assert add_resp.status_code == 200
    add_manifest = add_resp.json()
    ch3 = next(n for n in add_manifest["nodes"] if n["code"] == "CH-3")
    assert abs(ch3["links"][0]["bearing_deg"] - 180.0) < 0.5
    ch2 = next(n for n in add_manifest["nodes"] if n["spot_id"] == "central_hall_2")
    assert any(lnk["to_spot_id"] == ch3["spot_id"] and lnk["bearing_deg"] == 0.0 for lnk in ch2["links"])

    # 4. Link a real demo synthetic session to CH-1 and run /stitch-all with fast preset
    demo_resp = client.post("/api/demo/create?plan_id=swivel_12&quality=fast&auto_stitch=false")
    assert demo_resp.status_code == 200
    demo_id = demo_resp.json()["id"]

    link_resp = client.patch(
        f"/api/tours/{tour_id}/spots/central_hall_1",
        json={"session_id": demo_id},
    )
    assert link_resp.status_code == 200

    # Verify disk manifest and README exist
    tdir = tmp_path / "tours" / tour_id
    assert (tdir / "tour_manifest.json").exists()
    readme = (tdir / "README_FOR_AGENT.md").read_text(encoding="utf-8")
    assert "sphere360.tour.v1" in readme
    assert "aisle_1_entry" in readme

    # Queue stitch-all in fast mode and wait for completion
    st_resp = client.post(
        f"/api/tours/{tour_id}/stitch-all",
        json={"quality": "fast", "parallax_refine": False, "optical_flow_seams": False},
    )
    assert st_resp.status_code == 200
    assert "central_hall_1" in st_resp.json()["queued_spot_ids"]

    deadline = time.time() + 60.0
    final_manifest = None
    while time.time() < deadline:
        m_now = client.get(f"/api/tours/{tour_id}/manifest.json").json()
        ch1 = next(n for n in m_now["nodes"] if n["spot_id"] == "central_hall_1")
        if ch1["status"] == "stitched":
            final_manifest = m_now
            break
        time.sleep(0.3)

    assert final_manifest is not None
    ch1 = next(n for n in final_manifest["nodes"] if n["spot_id"] == "central_hall_1")
    assert ch1["assets"]["panorama_file"] == "panoramas/central_hall_1.jpg"
    assert ch1["assets"]["width"] == 2048

    # 5. Export ZIP bundle and check contents
    zip_resp = client.get(f"/api/tours/{tour_id}/bundle.zip")
    assert zip_resp.status_code == 200
    with zipfile.ZipFile(io.BytesIO(zip_resp.content), "r") as zf:
        names = set(zf.namelist())
        assert "tour_manifest.json" in names
        assert "README_FOR_AGENT.md" in names
        assert "panoramas/central_hall_1.jpg" in names
        assert "previews/central_hall_1_preview.jpg" in names
        parsed = json.loads(zf.read("tour_manifest.json").decode("utf-8"))
        assert parsed["summary"]["stitched_spots"] == 1

    # 6. Calling start-session on completed CH-1 without force_new preserves existing stitched session
    reuse_resp = client.post(f"/api/tours/{tour_id}/spots/central_hall_1/start-session", json={"plan_id": "swivel_16"})
    assert reuse_resp.status_code == 200
    assert reuse_resp.json()["session"]["id"] == demo_id


def _make_rich_equirect_canvas(w: int = 1024, h: int = 512) -> np.ndarray:
    """Create a rich asymmetric synthetic equirectangular panorama with ceiling grid + horizon texture."""
    rng = np.random.default_rng(42)
    img = np.zeros((h, w, 3), dtype=np.uint8)
    img[:, :] = (44, 52, 64)

    # Distinct asymmetrical landmarks & random SIFT textures around the horizon
    palette = [(60, 180, 240), (220, 90, 60), (80, 210, 140), (235, 195, 70), (190, 95, 225)]
    for idx in range(48):
        x = int((idx * 173 + rng.integers(10, 90)) % (w - 40))
        y = int(rng.integers(int(h * 0.28), int(h * 0.70)))
        bw = int(rng.integers(24, 68))
        bh = int(rng.integers(28, 92))
        col = palette[idx % len(palette)]
        cv2.rectangle(img, (x, y), (x + bw, y + bh), col, -1)
        cv2.rectangle(img, (x + 4, y + 4), (x + bw - 4, y + bh - 4), (25, 30, 38), 2)
        cv2.circle(img, (x + bw // 2, y + bh // 2), max(4, min(bw, bh) // 4), (245, 245, 245), 2)
        cv2.putText(img, f"P{idx}", (x + 5, y + bh - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (15, 20, 25), 2)

    # Manhattan ceiling beams along equirectangular upper band
    for bx in range(0, w, 64):
        cv2.line(img, (bx, int(h * 0.14)), (bx, int(h * 0.34)), (170, 180, 195), 3)
    for by in range(int(h * 0.15), int(h * 0.34), 24):
        cv2.line(img, (0, by), (w, by), (145, 155, 170), 2)
    return img


def test_auto_align_headings_roll_north_bundle_and_walk_route(tmp_path: Path) -> None:
    store = SessionStore(tmp_path / "sessions")
    app = create_app(store=store, certs_dir=tmp_path / "certs")
    client = TestClient(app)

    # /walk 3D Street View Walker route serves HTML cleanly
    walk_resp = client.get("/walk")
    assert walk_resp.status_code == 200
    assert "Street View" in walk_resp.text

    tour_id = "office_4_aisles_main"
    base = _make_rich_equirect_canvas(1024, 512)

    spots_and_headings = [
        ("central_hall_1", 0.0),
        ("aisle_1_entry", 117.0),
        ("aisle_2_entry", 245.0),
    ]

    for spot_id, true_heading in spots_and_headings:
        s = store.create_session(title=f"Spot {spot_id}", plan_id="swivel_16", tour_id=tour_id, spot_id=spot_id)
        out_dir = store.session_dir(s.id) / "outputs"
        out_dir.mkdir(parents=True, exist_ok=True)
        shift_px = int(round((true_heading / 360.0) * base.shape[1]))
        # Simulates camera starting facing `true_heading`: true North moves left by shift_px
        rotated = np.roll(base, -shift_px, axis=1)
        ok_p, buf_p = cv2.imencode(".jpg", rotated, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
        assert ok_p
        (out_dir / "panorama.jpg").write_bytes(buf_p.tobytes())
        (out_dir / "preview.jpg").write_bytes(buf_p.tobytes())
        store.set_progress(s.id, "completed", "done", 100, "Done")
        assert client.patch(f"/api/tours/{tour_id}/spots/{spot_id}", json={"session_id": s.id}).status_code == 200

    # Auto-align using central_hall_1 anchored at 0°
    align_resp = client.post(
        f"/api/tours/{tour_id}/auto-align",
        json={"anchor_spot_id": "central_hall_1", "anchor_north_offset_deg": 0.0, "snap_manhattan": True},
    )
    assert align_resp.status_code == 200
    aligned = align_resp.json()["aligned_headings"]

    for spot_id, true_heading in spots_and_headings:
        err = abs(((aligned[spot_id] - true_heading + 180.0) % 360.0) - 180.0)
        assert err < 3.0, f"{spot_id}: expected {true_heading}°, got {aligned[spot_id]}° (err={err}°)"

    # Export North-rolled ZIP bundle and verify pixels + manifest north_offset_deg==0.0
    zip_resp = client.get(f"/api/tours/{tour_id}/bundle.zip?roll_north=1")
    assert zip_resp.status_code == 200
    with zipfile.ZipFile(io.BytesIO(zip_resp.content), "r") as zf:
        parsed = json.loads(zf.read("tour_manifest.json").decode("utf-8"))
        assert parsed.get("north_aligned_pixels") is True
        imgs: dict[str, np.ndarray] = {}
        for spot_id, _ in spots_and_headings:
            nd = next(n for n in parsed["nodes"] if n["spot_id"] == spot_id)
            assert nd["north_offset_deg"] == 0.0
            raw = zf.read(f"panoramas/{spot_id}.jpg")
            arr = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
            assert arr is not None
            imgs[spot_id] = arr

        # Center strip around u=0.5 (cols 420..600) must closely match across all rolled panoramas!
        ref_center = imgs["central_hall_1"][160:340, 420:600].astype(np.float32)
        for spot_id in ("aisle_1_entry", "aisle_2_entry"):
            cmp_center = imgs[spot_id][160:340, 420:600].astype(np.float32)
            mae = float(np.mean(np.abs(ref_center - cmp_center)))
            assert mae < 18.0, f"Rolled center mismatch for {spot_id}: MAE={mae}"


def test_angular_export_files_and_bundle_packaging(tmp_path: Path) -> None:
    expected_files = [
        "office-tour.models.ts",
        "street-view-engine.ts",
        "floorplan-svg.ts",
        "office-walker.service.ts",
        "office-walker.component.ts",
        "office-walker.component.html",
        "office-walker.component.css",
        "index.ts",
        "README.md",
    ]
    for name in expected_files:
        assert (ANGULAR_EXPORT_DIR / name).exists(), f"Missing Angular export file: {name}"

    for ts_core in ("office-tour.models.ts", "street-view-engine.ts", "floorplan-svg.ts"):
        proc = subprocess.run(
            ["node", "--check", str(ANGULAR_EXPORT_DIR / ts_core)],
            capture_output=True,
            text=True,
        )
        assert proc.returncode == 0, f"TS check failed for {ts_core}: {proc.stderr}"

    comp_src = (ANGULAR_EXPORT_DIR / "office-walker.component.ts").read_text(encoding="utf-8")
    assert "standalone: true" in comp_src
    assert "ChangeDetectionStrategy.OnPush" in comp_src
    assert "NgZone" in comp_src
    assert "ngOnDestroy()" in comp_src

    store = SessionStore(tmp_path / "sessions")
    app = create_app(store=store, certs_dir=tmp_path / "certs")
    client = TestClient(app)

    zip_resp = client.get("/api/tours/office_4_aisles_main/bundle.zip?roll_north=1")
    assert zip_resp.status_code == 200
    with zipfile.ZipFile(io.BytesIO(zip_resp.content), "r") as zf:
        names = set(zf.namelist())
        assert "tour_manifest.json" in names
        assert "README_FOR_AGENT.md" in names
        for name in expected_files:
            assert f"angular-office-walker/{name}" in names
        readme = zf.read("README_FOR_AGENT.md").decode("utf-8")
        assert "angular-office-walker/" in readme
