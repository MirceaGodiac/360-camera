"""FastAPI application serving Studio, Mobile Capture PWA, APIs, and live WebSockets."""

from __future__ import annotations

import asyncio
import base64
import json
import threading
import urllib.parse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Query, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles

from sphere360.config import (
    CAPTURE_PLANS,
    CERTS_DIR,
    HTTP_PORT,
    HTTPS_PORT,
    QUALITY_PRESETS,
    WEB_DIR,
)
from sphere360.models import (
    SessionCreateRequest,
    SessionInfo,
    ShotMeta,
    StitchConfig,
    StitchDiagnostics,
    TourAutoAlignRequest,
    TourCreateRequest,
    TourSpotCreateRequest,
    TourSpotUpdateRequest,
    TourStartSessionRequest,
)
from sphere360.network import (
    ensure_tls_certificates,
    get_adb_status,
    get_lan_ips,
    qr_to_svg,
    setup_adb_reverse,
)
from sphere360.stitcher.blender import get_gpu_status
from sphere360.stitcher.hugin_backend import detect_hugin_tools
from sphere360.stitcher.pipeline import run_stitch_pipeline
from sphere360.stitcher.synthetic import render_synthetic_capture_set
from sphere360.stitcher.tour_align import align_tour_headings
from sphere360.storage import SessionStore
from sphere360.tours import TourStore


class WebSocketHub:
    """Manages WebSocket rooms per session_id plus a 'global' dashboard channel."""

    def __init__(self) -> None:
        self._rooms: dict[str, set[WebSocket]] = {}
        self._lock = threading.RLock()

    async def connect(self, room: str, ws: WebSocket) -> None:
        await ws.accept()
        with self._lock:
            self._rooms.setdefault(room, set()).add(ws)

    def disconnect(self, room: str, ws: WebSocket) -> None:
        with self._lock:
            clients = self._rooms.get(room)
            if clients:
                clients.discard(ws)
                if not clients:
                    self._rooms.pop(room, None)

    async def broadcast(self, room: str, payload: dict[str, Any], also_global: bool = True) -> None:
        targets: list[tuple[str, WebSocket]] = []
        with self._lock:
            for ws in self._rooms.get(room, set()):
                targets.append((room, ws))
            if also_global and room != "global":
                for ws in self._rooms.get("global", set()):
                    targets.append(("global", ws))
        if not targets:
            return
        text = json.dumps(payload)
        dead: list[tuple[str, WebSocket]] = []
        for r, ws in targets:
            try:
                await ws.send_text(text)
            except Exception:
                dead.append((r, ws))
        for r, ws in dead:
            self.disconnect(r, ws)


def _parse_shot_meta_header(raw_header: str | None) -> ShotMeta:
    if not raw_header:
        return ShotMeta()
    candidates = [raw_header]
    try:
        candidates.append(urllib.parse.unquote(raw_header))
    except Exception:
        pass
    try:
        candidates.append(base64.b64decode(raw_header).decode("utf-8"))
    except Exception:
        pass
    for c in candidates:
        c = c.strip()
        if c.startswith("{"):
            try:
                return ShotMeta.model_validate_json(c)
            except Exception:
                pass
    return ShotMeta()


def create_app(
    store: SessionStore | None = None,
    http_port: int = HTTP_PORT,
    https_port: int = HTTPS_PORT,
    certs_dir: Path = CERTS_DIR,
) -> FastAPI:
    app = FastAPI(title="SphereSpin 360", version="0.1.0")
    session_store = store or SessionStore()
    tour_store = TourStore(tours_dir=session_store.sessions_dir.parent / "tours")
    default_tour = tour_store.ensure_default_tour()
    tour_store.sync_manifest_files(default_tour.id, session_store)
    hub = WebSocketHub()
    # Single worker avoids GTX 1650 CUDA OOM when queueing multiple tour spots
    executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="sphere-stitch")
    active_stitches: set[str] = set()
    stitch_lock = threading.Lock()

    app.state.store = session_store
    app.state.tour_store = tour_store
    app.state.hub = hub

    def _compute_system_info(request_host: str | None = None) -> dict[str, Any]:
        lan_ips = get_lan_ips()
        primary_ip = lan_ips[0] if lan_ips else "127.0.0.1"
        https_urls = [f"https://{ip}:{https_port}/capture" for ip in lan_ips]
        if not https_urls:
            https_urls = [f"https://127.0.0.1:{https_port}/capture"]
        capture_url = https_urls[0]
        studio_url = f"http://localhost:{http_port}"
        active_tours = tour_store.list_tours()
        def_tour_id = active_tours[0].id if active_tours else default_tour.id
        return {
            "lan_ips": lan_ips,
            "primary_ip": primary_ip,
            "http_port": http_port,
            "https_port": https_port,
            "studio_url": studio_url,
            "capture_url": capture_url,
            "capture_urls": https_urls,
            "adb_capture_url": f"http://localhost:{http_port}/capture",
            "qr_svg": qr_to_svg(capture_url, size_px=220),
            "hugin": detect_hugin_tools(),
            "gpu": get_gpu_status(),
            "adb": get_adb_status(),
            "plans": CAPTURE_PLANS,
            "presets": QUALITY_PRESETS,
            "default_tour_id": def_tour_id,
        }

    def _start_stitch_thread(
        session_id: str,
        config: StitchConfig,
        loop: asyncio.AbstractEventLoop | None,
    ) -> None:
        def broadcast_sync(payload: dict[str, Any]) -> None:
            if loop is not None and loop.is_running():
                asyncio.run_coroutine_threadsafe(
                    hub.broadcast(session_id, payload, also_global=True),
                    loop,
                )

        def worker() -> None:
            try:
                session = session_store.get_session(session_id)
                if session is None:
                    return
                sdir = session_store.session_dir(session_id)
                shots_dir = sdir / "shots"
                outputs_dir = sdir / "outputs"
                image_paths = [shots_dir / s.filename for s in session.shots]
                metas = [s.meta for s in session.shots]

                def on_progress(stage: str, percent: int, message: str) -> None:
                    session_store.set_progress(session_id, "running", stage, percent, message)
                    broadcast_sync(
                        {
                            "type": "stitch_progress",
                            "session_id": session_id,
                            "status": "running",
                            "stage": stage,
                            "percent": percent,
                            "message": message,
                        }
                    )

                diag: StitchDiagnostics = run_stitch_pipeline(
                    image_paths=image_paths,
                    metas=metas,
                    output_dir=outputs_dir,
                    config=config,
                    progress_cb=on_progress,
                )
                updated = session_store.set_progress(
                    session_id,
                    "completed",
                    "done",
                    100,
                    f"Completed in {diag.total_time_s:.1f}s",
                    diagnostics=diag,
                )
                broadcast_sync(
                    {
                        "type": "stitch_complete",
                        "session_id": session_id,
                        "session": updated.model_dump() if updated else None,
                    }
                )
                if updated and updated.tour_id:
                    tour_store.sync_manifest_files(updated.tour_id, session_store)
                    broadcast_sync({"type": "tour_updated", "tour_id": updated.tour_id})
            except Exception as exc:
                msg = str(exc)
                failed = session_store.set_progress(session_id, "failed", "error", 0, msg)
                broadcast_sync(
                    {
                        "type": "stitch_error",
                        "session_id": session_id,
                        "error": msg,
                    }
                )
                if failed and failed.tour_id:
                    tour_store.sync_manifest_files(failed.tour_id, session_store)
                    broadcast_sync({"type": "tour_updated", "tour_id": failed.tour_id})
            finally:
                with stitch_lock:
                    active_stitches.discard(session_id)

        executor.submit(worker)

    # --- Static Frontend Routes ---
    @app.get("/", include_in_schema=False)
    @app.get("/studio", include_in_schema=False)
    @app.get("/studio/", include_in_schema=False)
    def serve_studio() -> FileResponse:
        return FileResponse(WEB_DIR / "studio" / "index.html")

    @app.get("/capture", include_in_schema=False)
    @app.get("/capture/", include_in_schema=False)
    def serve_capture() -> FileResponse:
        return FileResponse(WEB_DIR / "capture" / "index.html")

    @app.get("/walk", include_in_schema=False)
    @app.get("/walk/", include_in_schema=False)
    def serve_walk() -> FileResponse:
        return FileResponse(WEB_DIR / "walk" / "index.html")

    @app.get("/manifest.webmanifest", include_in_schema=False)
    def serve_manifest() -> FileResponse:
        return FileResponse(
            WEB_DIR / "manifest.webmanifest",
            media_type="application/manifest+json",
        )

    @app.get("/sw.js", include_in_schema=False)
    def serve_sw() -> FileResponse:
        return FileResponse(WEB_DIR / "sw.js", media_type="application/javascript")

    app.mount("/shared", StaticFiles(directory=str(WEB_DIR / "shared")), name="shared")
    app.mount("/studio-assets", StaticFiles(directory=str(WEB_DIR / "studio")), name="studio-assets")
    app.mount("/capture-assets", StaticFiles(directory=str(WEB_DIR / "capture")), name="capture-assets")
    app.mount("/walk-assets", StaticFiles(directory=str(WEB_DIR / "walk")), name="walk-assets")

    # --- System & Network Endpoints ---
    @app.get("/api/system")
    def api_system(request: Request) -> JSONResponse:
        info = _compute_system_info(request.headers.get("host"))
        return JSONResponse(info)

    @app.get("/api/qr.svg")
    def api_qr_svg(url: str | None = Query(default=None)) -> Response:
        if not url:
            lan_ips = get_lan_ips()
            primary_ip = lan_ips[0] if lan_ips else "127.0.0.1"
            url = f"https://{primary_ip}:{https_port}/capture"
        svg = qr_to_svg(url, size_px=240)
        return Response(content=svg, media_type="image/svg+xml")

    @app.get("/api/ca.crt")
    def api_ca_cert() -> Response:
        ca_path, _, _ = ensure_tls_certificates(certs_dir, get_lan_ips())
        return Response(
            content=ca_path.read_bytes(),
            media_type="application/x-x509-ca-cert",
            headers={"Content-Disposition": 'attachment; filename="SphereSpin360-CA.crt"'},
        )

    @app.post("/api/adb/reverse")
    def api_adb_reverse() -> JSONResponse:
        res = setup_adb_reverse(http_port)
        return JSONResponse(res)

    # --- Session CRUD ---
    @app.get("/api/sessions", response_model=list[SessionInfo])
    def api_list_sessions() -> list[SessionInfo]:
        return session_store.list_sessions()

    @app.post("/api/sessions", response_model=SessionInfo)
    async def api_create_session(payload: SessionCreateRequest | None = None) -> SessionInfo:
        req = payload or SessionCreateRequest()
        session = session_store.create_session(
            title=req.title,
            plan_id=req.plan_id,
            tour_id=req.tour_id,
            spot_id=req.spot_id,
            spot_code=req.spot_code,
            spot_label=req.spot_label,
        )
        await hub.broadcast(
            "global",
            {"type": "session_created", "session": session.model_dump()},
            also_global=False,
        )
        return session

    @app.get("/api/sessions/{session_id}", response_model=SessionInfo)
    def api_get_session(session_id: str) -> SessionInfo:
        session = session_store.get_session(session_id)
        if session is None:
            raise HTTPException(status_code=404, detail="Session not found")
        return session

    @app.delete("/api/sessions/{session_id}")
    async def api_delete_session(session_id: str) -> dict[str, Any]:
        existing = session_store.get_session(session_id)
        ok = session_store.delete_session(session_id)
        if not ok:
            raise HTTPException(status_code=404, detail="Session not found")
        if existing and existing.tour_id and existing.spot_id:
            tour_store.update_spot(
                existing.tour_id,
                existing.spot_id,
                TourSpotUpdateRequest(unlink_session=True),
            )
            tour_store.sync_manifest_files(existing.tour_id, session_store)
            await hub.broadcast("global", {"type": "tour_updated", "tour_id": existing.tour_id}, also_global=False)
        await hub.broadcast(
            session_id,
            {"type": "session_deleted", "session_id": session_id},
            also_global=True,
        )
        return {"ok": True, "id": session_id}

    # --- Shot Upload & Management (no python-multipart required!) ---
    @app.post("/api/sessions/{session_id}/shots")
    async def api_upload_shot(session_id: str, request: Request) -> JSONResponse:
        if session_store.get_session(session_id) is None:
            raise HTTPException(status_code=404, detail="Session not found")

        ctype = (request.headers.get("content-type") or "").lower()
        if "application/json" in ctype:
            body_json = await request.json()
            b64 = str(body_json.get("image_base64", ""))
            if "," in b64 and b64.startswith("data:"):
                b64 = b64.split(",", 1)[1]
            raw_bytes = base64.b64decode(b64)
            meta_obj = body_json.get("meta") or {}
            meta = ShotMeta.model_validate(meta_obj)
        else:
            raw_bytes = await request.body()
            if not raw_bytes:
                raise HTTPException(status_code=400, detail="Empty image body")
            meta = _parse_shot_meta_header(request.headers.get("x-shot-meta"))

        try:
            record = session_store.add_shot(session_id, raw_bytes, meta)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        updated = session_store.get_session(session_id)
        await hub.broadcast(
            session_id,
            {
                "type": "shot_added",
                "session_id": session_id,
                "shot": record.model_dump(),
                "shot_count": len(updated.shots) if updated else 0,
            },
            also_global=True,
        )
        if updated and updated.tour_id:
            tour_store.sync_manifest_files(updated.tour_id, session_store)
            await hub.broadcast("global", {"type": "tour_updated", "tour_id": updated.tour_id}, also_global=False)
        return JSONResponse(record.model_dump())

    @app.delete("/api/sessions/{session_id}/shots/{shot_id}")
    async def api_delete_shot(session_id: str, shot_id: str) -> JSONResponse:
        updated = session_store.delete_shot(session_id, shot_id)
        if updated is None:
            raise HTTPException(status_code=404, detail="Session not found")
        await hub.broadcast(
            session_id,
            {
                "type": "shot_removed",
                "session_id": session_id,
                "shot_id": shot_id,
                "shots": [s.model_dump() for s in updated.shots],
            },
            also_global=True,
        )
        if updated.tour_id:
            tour_store.sync_manifest_files(updated.tour_id, session_store)
            await hub.broadcast("global", {"type": "tour_updated", "tour_id": updated.tour_id}, also_global=False)
        return JSONResponse(updated.model_dump())

    @app.get("/api/sessions/{session_id}/shots/{shot_id}/image")
    def api_get_shot_image(session_id: str, shot_id: str) -> FileResponse:
        session = session_store.get_session(session_id)
        if session is None:
            raise HTTPException(status_code=404, detail="Session not found")
        shot = next((s for s in session.shots if s.id == shot_id), None)
        if shot is None:
            raise HTTPException(status_code=404, detail="Shot not found")
        path = session_store.session_dir(session_id) / "shots" / shot.filename
        if not path.exists():
            raise HTTPException(status_code=404, detail="Image file missing")
        return FileResponse(path, media_type="image/jpeg")

    @app.get("/api/sessions/{session_id}/shots/{shot_id}/thumb")
    def api_get_shot_thumb(session_id: str, shot_id: str) -> FileResponse:
        session = session_store.get_session(session_id)
        if session is None:
            raise HTTPException(status_code=404, detail="Session not found")
        shot = next((s for s in session.shots if s.id == shot_id), None)
        if shot is None:
            raise HTTPException(status_code=404, detail="Shot not found")
        path = session_store.session_dir(session_id) / "shots" / shot.thumb_filename
        if not path.exists():
            raise HTTPException(status_code=404, detail="Thumbnail file missing")
        return FileResponse(path, media_type="image/jpeg")

    # --- Stitching & Outputs ---
    @app.post("/api/sessions/{session_id}/stitch")
    async def api_stitch_session(session_id: str, config: StitchConfig | None = None) -> JSONResponse:
        session = session_store.get_session(session_id)
        if session is None:
            raise HTTPException(status_code=404, detail="Session not found")
        if len(session.shots) < 2:
            raise HTTPException(status_code=400, detail="Need at least 2 shots to stitch")

        with stitch_lock:
            if session_id in active_stitches:
                raise HTTPException(status_code=409, detail="Stitch already in progress for this session")
            active_stitches.add(session_id)

        cfg = config or StitchConfig()
        session_store.set_progress(session_id, "running", "queued", 1, "Queued stitch job...")
        loop = asyncio.get_running_loop()
        _start_stitch_thread(session_id, cfg, loop)
        return JSONResponse({"ok": True, "session_id": session_id, "config": cfg.model_dump()})

    @app.post("/api/demo/create")
    async def api_create_demo(
        plan_id: str = Query(default="swivel_12"),
        quality: str = Query(default="high"),
        auto_stitch: bool = Query(default=True),
    ) -> JSONResponse:
        session = session_store.create_session(title="Synthetic 360° Studio Room", plan_id=plan_id)
        shots_data, _ = await asyncio.to_thread(
            render_synthetic_capture_set,
            plan_id=plan_id,
            img_w=768,
            img_h=1024,
            k1=-0.09,
        )
        import cv2

        for bgr, meta in shots_data:
            ok, buf = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, 92])
            if ok:
                session_store.add_shot(session.id, buf.tobytes(), meta)

        updated = session_store.get_session(session.id)
        await hub.broadcast(
            "global",
            {"type": "session_created", "session": updated.model_dump() if updated else None},
            also_global=False,
        )

        if auto_stitch:
            q_val = quality if quality in QUALITY_PRESETS else "high"
            cfg = StitchConfig(quality=q_val)  # type: ignore[arg-type]
            with stitch_lock:
                active_stitches.add(session.id)
            session_store.set_progress(session.id, "running", "queued", 1, "Starting demo stitch...")
            loop = asyncio.get_running_loop()
            _start_stitch_thread(session.id, cfg, loop)
            updated = session_store.get_session(session.id)

        return JSONResponse(updated.model_dump() if updated else {})

    @app.get("/api/sessions/{session_id}/panorama.jpg")
    def api_get_panorama(session_id: str, download: bool = Query(default=False)) -> FileResponse:
        path = session_store.session_dir(session_id) / "outputs" / "panorama.jpg"
        if not path.exists():
            raise HTTPException(status_code=404, detail="Panorama not stitched yet")
        headers = (
            {"Content-Disposition": f'attachment; filename="SphereSpin360_{session_id}.jpg"'}
            if download
            else {}
        )
        return FileResponse(path, media_type="image/jpeg", headers=headers)

    @app.get("/api/sessions/{session_id}/preview.jpg")
    def api_get_preview(session_id: str) -> FileResponse:
        path = session_store.session_dir(session_id) / "outputs" / "preview.jpg"
        if not path.exists():
            path = session_store.session_dir(session_id) / "outputs" / "panorama.jpg"
        if not path.exists():
            raise HTTPException(status_code=404, detail="Preview not available")
        return FileResponse(path, media_type="image/jpeg")

    @app.get("/api/sessions/{session_id}/seams.jpg")
    def api_get_seams(session_id: str) -> FileResponse:
        path = session_store.session_dir(session_id) / "outputs" / "seams_overlay.jpg"
        if not path.exists():
            raise HTTPException(status_code=404, detail="Seam overlay not available")
        return FileResponse(path, media_type="image/jpeg")

    @app.get("/api/sessions/{session_id}/diagnostics")
    def api_get_diagnostics(session_id: str) -> JSONResponse:
        path = session_store.session_dir(session_id) / "outputs" / "diagnostics.json"
        if not path.exists():
            raise HTTPException(status_code=404, detail="Diagnostics not available")
        return JSONResponse(json.loads(path.read_text(encoding="utf-8")))

    # --- 4-Aisle Architectural Office Tour & Agent Manifest ---
    @app.get("/api/tours")
    def api_list_tours() -> JSONResponse:
        manifests = [tour_store.build_agent_manifest(t, session_store) for t in tour_store.list_tours()]
        return JSONResponse(manifests)

    @app.post("/api/tours")
    async def api_create_tour(req: TourCreateRequest) -> JSONResponse:
        tour = tour_store.create_tour(req)
        manifest = tour_store.sync_manifest_files(tour.id, session_store)
        await hub.broadcast("global", {"type": "tour_updated", "tour_id": tour.id}, also_global=False)
        return JSONResponse(manifest)

    @app.get("/api/tours/{tour_id}")
    def api_get_tour(tour_id: str) -> JSONResponse:
        tour = tour_store.get_tour(tour_id)
        if tour is None:
            raise HTTPException(status_code=404, detail="Tour not found")
        return JSONResponse(tour_store.build_agent_manifest(tour, session_store))

    @app.patch("/api/tours/{tour_id}/spots/{spot_id}")
    async def api_update_tour_spot(
        tour_id: str,
        spot_id: str,
        req: TourSpotUpdateRequest,
    ) -> JSONResponse:
        existing_tour = tour_store.get_tour(tour_id)
        if existing_tour is None:
            raise HTTPException(status_code=404, detail="Tour not found")
        existing_spot = next((s for s in existing_tour.spots if s.id == spot_id), None)
        if existing_spot is None:
            raise HTTPException(status_code=404, detail="Spot not found")

        prev_sid = existing_spot.session_id
        if req.session_id:
            linked_session = session_store.get_session(req.session_id)
            if linked_session is None:
                raise HTTPException(status_code=404, detail="Linked session not found")

        updated = tour_store.update_spot(tour_id, spot_id, req)
        if updated is None:
            raise HTTPException(status_code=404, detail="Tour or spot not found")
        updated_spot = next(s for s in updated.spots if s.id == spot_id)

        # Keep reverse tags on SessionInfo in sync
        if req.unlink_session and prev_sid:
            prev_sess = session_store.get_session(prev_sid)
            if prev_sess is not None:
                prev_sess.tour_id = None
                prev_sess.spot_id = None
                prev_sess.spot_code = None
                prev_sess.spot_label = None
                session_store.update_session(prev_sess)
        elif req.session_id:
            sess = session_store.get_session(req.session_id)
            if sess is not None:
                sess.tour_id = tour_id
                sess.spot_id = spot_id
                sess.spot_code = updated_spot.code
                sess.spot_label = updated_spot.label
                session_store.update_session(sess)
        elif updated_spot.session_id:
            sess = session_store.get_session(updated_spot.session_id)
            if sess is not None:
                sess.spot_code = updated_spot.code
                sess.spot_label = updated_spot.label
                session_store.update_session(sess)

        manifest = tour_store.sync_manifest_files(tour_id, session_store)
        await hub.broadcast("global", {"type": "tour_updated", "tour_id": tour_id}, also_global=False)
        return JSONResponse(manifest)

    @app.post("/api/tours/{tour_id}/spots")
    async def api_add_tour_spot(tour_id: str, req: TourSpotCreateRequest) -> JSONResponse:
        updated = tour_store.add_spot(tour_id, req)
        if updated is None:
            raise HTTPException(status_code=404, detail="Tour not found")
        manifest = tour_store.sync_manifest_files(tour_id, session_store)
        await hub.broadcast("global", {"type": "tour_updated", "tour_id": tour_id}, also_global=False)
        return JSONResponse(manifest)

    @app.post("/api/tours/{tour_id}/spots/{spot_id}/start-session")
    async def api_start_spot_session(
        tour_id: str,
        spot_id: str,
        req: TourStartSessionRequest | None = None,
    ) -> JSONResponse:
        tour = tour_store.get_tour(tour_id)
        if tour is None:
            raise HTTPException(status_code=404, detail="Tour not found")
        spot = next((s for s in tour.spots if s.id == spot_id), None)
        if spot is None:
            raise HTTPException(status_code=404, detail="Spot not found")

        body = req or TourStartSessionRequest()
        plan_id = body.plan_id if body.plan_id in CAPTURE_PLANS else "swivel_16"

        # Reuse existing non-failed session unless explicitly forced to start a new spin
        existing = session_store.get_session(spot.session_id) if spot.session_id else None
        if (
            existing is not None
            and not body.force_new
            and existing.status in ("capturing", "stitching", "completed")
        ):
            manifest = tour_store.sync_manifest_files(tour_id, session_store)
            return JSONResponse({"session": existing.model_dump(), "manifest": manifest})

        session = session_store.create_session(
            title=f"[{spot.code}] {spot.label}",
            plan_id=plan_id,
            tour_id=tour.id,
            spot_id=spot.id,
            spot_code=spot.code,
            spot_label=spot.label,
        )
        tour_store.update_spot(tour_id, spot_id, TourSpotUpdateRequest(session_id=session.id))
        manifest = tour_store.sync_manifest_files(tour_id, session_store)
        await hub.broadcast("global", {"type": "session_created", "session": session.model_dump()}, also_global=False)
        await hub.broadcast("global", {"type": "tour_updated", "tour_id": tour_id}, also_global=False)
        return JSONResponse({"session": session.model_dump(), "manifest": manifest})

    @app.post("/api/tours/{tour_id}/stitch-all")
    async def api_stitch_all_tour_spots(tour_id: str, config: StitchConfig | None = None) -> JSONResponse:
        tour = tour_store.get_tour(tour_id)
        if tour is None:
            raise HTTPException(status_code=404, detail="Tour not found")

        cfg = config or StitchConfig()
        loop = asyncio.get_running_loop()
        queued: list[str] = []
        skipped: list[dict[str, str]] = []

        for spot in sorted(tour.spots, key=lambda s: s.order):
            if not spot.session_id:
                skipped.append({"spot_id": spot.id, "reason": "no_session"})
                continue
            sess = session_store.get_session(spot.session_id)
            if sess is None or len(sess.shots) < 2:
                skipped.append({"spot_id": spot.id, "reason": "insufficient_shots"})
                continue
            if sess.has_panorama and sess.status == "completed":
                skipped.append({"spot_id": spot.id, "reason": "already_stitched"})
                continue
            with stitch_lock:
                if sess.id in active_stitches:
                    skipped.append({"spot_id": spot.id, "reason": "already_running"})
                    continue
                active_stitches.add(sess.id)
            session_store.set_progress(sess.id, "running", "queued", 1, f"Queued tour spot {spot.code}...")
            _start_stitch_thread(sess.id, cfg, loop)
            queued.append(spot.id)

        manifest = tour_store.sync_manifest_files(tour_id, session_store)
        await hub.broadcast("global", {"type": "tour_updated", "tour_id": tour_id}, also_global=False)
        return JSONResponse({"ok": True, "queued_spot_ids": queued, "skipped": skipped, "manifest": manifest})

    @app.get("/api/tours/{tour_id}/manifest.json")
    def api_get_tour_manifest(tour_id: str, download: bool = Query(default=False)) -> JSONResponse:
        manifest = tour_store.sync_manifest_files(tour_id, session_store)
        if manifest is None:
            raise HTTPException(status_code=404, detail="Tour not found")
        headers = (
            {"Content-Disposition": f'attachment; filename="{tour_id}_manifest.json"'}
            if download
            else {}
        )
        return JSONResponse(content=manifest, headers=headers)

    @app.post("/api/tours/{tour_id}/auto-align")
    async def api_auto_align_tour(
        tour_id: str,
        req: TourAutoAlignRequest | None = None,
    ) -> JSONResponse:
        tour = tour_store.get_tour(tour_id)
        if tour is None:
            raise HTTPException(status_code=404, detail="Tour not found")

        body = req or TourAutoAlignRequest()
        result = await asyncio.to_thread(
            align_tour_headings,
            tour,
            session_store,
            body.anchor_spot_id,
            body.anchor_north_offset_deg,
            body.snap_manhattan,
        )

        for sid, north_deg in result["aligned_headings"].items():
            tour_store.update_spot(
                tour_id,
                sid,
                TourSpotUpdateRequest(north_offset_deg=float(north_deg)),
            )

        manifest = tour_store.sync_manifest_files(tour_id, session_store)
        await hub.broadcast("global", {"type": "tour_updated", "tour_id": tour_id}, also_global=False)
        return JSONResponse({"ok": True, **result, "manifest": manifest})

    @app.get("/api/tours/{tour_id}/bundle.zip")
    def api_get_tour_bundle(tour_id: str, roll_north: bool = Query(default=False)) -> Response:
        blob = tour_store.export_bundle_zip(tour_id, session_store, roll_north=roll_north)
        if blob is None:
            raise HTTPException(status_code=404, detail="Tour not found")
        return Response(
            content=blob,
            media_type="application/zip",
            headers={"Content-Disposition": f'attachment; filename="SphereSpin360_{tour_id}_bundle.zip"'},
        )

    # --- WebSockets ---
    @app.websocket("/ws/{room_id}")
    async def ws_room(websocket: WebSocket, room_id: str) -> None:
        await hub.connect(room_id, websocket)
        try:
            while True:
                raw = await websocket.receive_text()
                try:
                    msg = json.loads(raw)
                except Exception:
                    continue
                mtype = msg.get("type")
                if mtype == "pose_telemetry":
                    # Relay live phone orientation radar to Laptop Studio without persisting
                    await hub.broadcast(
                        room_id,
                        {
                            "type": "pose_telemetry",
                            "session_id": room_id,
                            "yaw": msg.get("yaw", 0.0),
                            "pitch": msg.get("pitch", 0.0),
                            "roll": msg.get("roll", 0.0),
                            "speed": msg.get("speed", 0.0),
                            "target_index": msg.get("target_index", 0),
                            "captured_count": msg.get("captured_count", 0),
                        },
                        also_global=True,
                    )
                elif mtype == "ping":
                    await websocket.send_text('{"type":"pong"}')
        except WebSocketDisconnect:
            hub.disconnect(room_id, websocket)
        except Exception:
            hub.disconnect(room_id, websocket)

    return app
