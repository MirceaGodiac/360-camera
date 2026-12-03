"""API, TLS certificate, OpenCV QR decoding, WebSocket, and async demo stitch tests."""

from __future__ import annotations

import json
import re
import time
from pathlib import Path

import cv2
import numpy as np
from cryptography import x509
from fastapi.testclient import TestClient

from run import format_startup_banner
from sphere360.network import ensure_tls_certificates, qr_to_terminal_ascii
from sphere360.server import create_app
from sphere360.stitcher.xmp import read_gpano_xmp
from sphere360.storage import SessionStore


def _svg_qr_to_decoded_text(svg_text: str) -> str:
    """Rasterize the generated QR SVG path matrix and verify OpenCV QRCodeDetector decodes it."""
    m = re.search(r'viewBox="0 0 (\d+) \1"', svg_text)
    assert m is not None
    n = int(m.group(1))
    canvas = np.full((n, n), 255, dtype=np.uint8)
    for rect in re.finditer(r"M(\d+),(\d+)h(\d+)v1h-\3z", svg_text):
        x0, y0, w = int(rect.group(1)), int(rect.group(2)), int(rect.group(3))
        canvas[y0, x0 : x0 + w] = 0
    big = cv2.resize(canvas, (0, 0), fx=8, fy=8, interpolation=cv2.INTER_NEAREST)
    big = cv2.GaussianBlur(big, (3, 3), 0.8)
    det = cv2.QRCodeDetector()
    val, _, _ = det.detectAndDecode(big)
    return val


def test_tls_certificates_have_valid_sans(tmp_path: Path) -> None:
    ca_path, srv_cert, srv_key = ensure_tls_certificates(tmp_path / "certs", ["192.168.1.42"])
    assert ca_path.exists() and srv_cert.exists() and srv_key.exists()

    cert = x509.load_pem_x509_certificate(srv_cert.read_bytes())
    san = cert.extensions.get_extension_for_class(x509.SubjectAlternativeName).value
    ips = {str(ip) for ip in san.get_values_for_type(x509.IPAddress)}
    dns = set(san.get_values_for_type(x509.DNSName))
    assert "127.0.0.1" in ips
    assert "192.168.1.42" in ips
    assert "localhost" in dns


def test_system_qr_and_ca_endpoints(tmp_path: Path) -> None:
    store = SessionStore(tmp_path / "sessions")
    app = create_app(store=store, certs_dir=tmp_path / "certs")
    client = TestClient(app)

    sys_resp = client.get("/api/system")
    assert sys_resp.status_code == 200
    sys_data = sys_resp.json()
    assert "plans" in sys_data and "swivel_12" in sys_data["plans"]

    qr_resp = client.get("/api/qr.svg")
    assert qr_resp.status_code == 200
    assert qr_resp.headers["content-type"].startswith("image/svg+xml")
    decoded = _svg_qr_to_decoded_text(qr_resp.text)
    assert decoded == sys_data["capture_url"]

    ca_resp = client.get("/api/ca.crt")
    assert ca_resp.status_code == 200
    assert b"BEGIN CERTIFICATE" in ca_resp.content


def test_session_upload_ws_and_demo_stitch(tmp_path: Path) -> None:
    store = SessionStore(tmp_path / "sessions")
    app = create_app(store=store, certs_dir=tmp_path / "certs")
    client = TestClient(app)

    # 1. Session CRUD + raw binary shot upload
    s_resp = client.post("/api/sessions", json={"title": "Test Room", "plan_id": "swivel_12"})
    assert s_resp.status_code == 200
    sid = s_resp.json()["id"]

    img = np.full((240, 180, 3), 128, dtype=np.uint8)
    ok, buf = cv2.imencode(".jpg", img)
    assert ok

    with client.websocket_connect(f"/ws/{sid}") as ws:
        ws.send_text(json.dumps({"type": "pose_telemetry", "yaw": 45.0, "pitch": 1.0, "roll": 0.0}))
        echo = json.loads(ws.receive_text())
        assert echo["type"] == "pose_telemetry"
        assert echo["yaw"] == 45.0

        up = client.post(
            f"/api/sessions/{sid}/shots",
            content=buf.tobytes(),
            headers={
                "Content-Type": "image/jpeg",
                "X-Shot-Meta": json.dumps({"index": 0, "yaw": 0.0, "pitch": 0.0, "roll": 0.0, "has_gyro": True}),
            },
        )
        assert up.status_code == 200
        shot_id = up.json()["id"]
        ws_msg = json.loads(ws.receive_text())
        assert ws_msg["type"] == "shot_added"
        assert ws_msg["shot"]["id"] == shot_id

    assert client.get(f"/api/sessions/{sid}/shots/{shot_id}/thumb").status_code == 200
    assert client.delete(f"/api/sessions/{sid}/shots/{shot_id}").status_code == 200
    assert client.delete(f"/api/sessions/{sid}").status_code == 200

    # 2. Demo session creation + async stitch completion
    demo_resp = client.post("/api/demo/create?plan_id=swivel_12&quality=fast&auto_stitch=true")
    assert demo_resp.status_code == 200
    demo_id = demo_resp.json()["id"]

    deadline = time.time() + 60.0
    final_state = None
    while time.time() < deadline:
        r = client.get(f"/api/sessions/{demo_id}")
        assert r.status_code == 200
        data = r.json()
        if data["status"] in ("completed", "failed"):
            final_state = data
            break
        time.sleep(0.4)

    assert final_state is not None
    assert final_state["status"] == "completed", f"Stitch failed: {final_state}"
    assert final_state["has_panorama"] is True

    pano_resp = client.get(f"/api/sessions/{demo_id}/panorama.jpg")
    assert pano_resp.status_code == 200
    xmp = read_gpano_xmp(pano_resp.content)
    assert xmp is not None
    assert xmp["FullPanoWidthPixels"] == 2048

    assert client.get(f"/api/sessions/{demo_id}/seams.jpg").status_code == 200
    diag_resp = client.get(f"/api/sessions/{demo_id}/diagnostics")
    assert diag_resp.status_code == 200
    assert diag_resp.json()["rms_reproj_px"] < 1.5


def _ansi_qr_to_decoded_text(ansi_qr: str) -> str:
    """Parse ANSI-styled half-block QR string back into a 2D pixel grid and decode with OpenCV."""
    ansi_re = re.compile(r"\x1b\[([0-9;]*)m")
    rows_top: list[list[int]] = []
    rows_bot: list[list[int]] = []
    for line in ansi_qr.splitlines():
        pos = 0
        style = ""
        top_row: list[int] = []
        bot_row: list[int] = []
        while pos < len(line):
            m = ansi_re.match(line, pos)
            if m:
                style = m.group(1)
                pos = m.end()
                continue
            ch = line[pos]
            pos += 1
            if style == "40":
                top_dark, bot_dark = True, True
            elif style == "107":
                top_dark, bot_dark = False, False
            elif style == "30;107" and ch == "▀":
                top_dark, bot_dark = True, False
            elif style == "30;107" and ch == "▄":
                top_dark, bot_dark = False, True
            else:
                raise AssertionError(f"Unexpected ANSI cell style={style!r} ch={ch!r}")
            top_row.append(0 if top_dark else 255)
            bot_row.append(0 if bot_dark else 255)
        rows_top.append(top_row)
        rows_bot.append(bot_row)

    grid: list[list[int]] = []
    for tr, br in zip(rows_top, rows_bot):
        grid.append(tr)
        grid.append(br)
    mat = np.array(grid, dtype=np.uint8)
    # Extra border ensures clean detection even with 3-module quiet zone
    mat = np.pad(mat, 2, mode="constant", constant_values=255)
    big = cv2.resize(mat, (0, 0), fx=8, fy=8, interpolation=cv2.INTER_NEAREST)
    big = cv2.GaussianBlur(big, (3, 3), 0.8)
    det = cv2.QRCodeDetector()
    val, _, _ = det.detectAndDecode(big)
    return val


def test_terminal_qr_ansi_decodes_and_banner_fits_compact_terminal(tmp_path: Path) -> None:
    url = "https://192.0.2.42:8443/capture"
    qr_text = qr_to_terminal_ascii(url)
    lines = qr_text.splitlines()
    assert len(lines) <= 18
    assert "\x1b[107m" in qr_text
    assert "\x1b[40m" in qr_text
    assert all(line.endswith("\x1b[0m") for line in lines)

    decoded = _ansi_qr_to_decoded_text(qr_text)
    assert decoded == url

    banner = format_startup_banner(
        studio_url="http://localhost:8080",
        capture_url=url,
        extra_ips=["198.51.100.12", "203.0.113.8"],
        adb_msg="ADB USB:  http://localhost:8080/capture",
        ca_path=tmp_path / "ca.crt",
        term_cols=100,
    )
    banner_lines = banner.splitlines()
    assert len(banner_lines) <= 19
    assert url in banner
    assert "http://localhost:8080" in banner
