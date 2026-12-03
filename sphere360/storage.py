"""Filesystem session storage for captured shots, thumbnails, and stitched outputs."""

from __future__ import annotations

import datetime as dt
import io
import json
import shutil
import threading
import uuid
from pathlib import Path

import cv2
import numpy as np
from PIL import ExifTags, Image, ImageOps

from sphere360.config import CAPTURE_PLANS, SESSIONS_DIR
from sphere360.models import SessionInfo, ShotMeta, ShotRecord, StitchDiagnostics, StitchProgress


def _now_iso() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")


def _extract_exif_focal_35mm(raw_bytes: bytes) -> float | None:
    """Best-effort EXIF 35mm-equivalent focal length extraction."""
    try:
        with Image.open(io.BytesIO(raw_bytes)) as img:
            exif = img.getexif()
            if not exif:
                return None
            tag_map = {ExifTags.TAGS.get(k, k): v for k, v in exif.items()}
            # Also check ExifIFD sub-IFD (tag 0x8769)
            exif_ifd = exif.get_ifd(0x8769)
            if exif_ifd:
                for k, v in exif_ifd.items():
                    tag_map[ExifTags.TAGS.get(k, k)] = v
            f35 = tag_map.get("FocalLengthIn35mmFilm")
            if f35 and float(f35) > 5.0:
                return float(f35)
    except Exception:
        return None
    return None


def _decode_and_normalize_image(raw_bytes: bytes) -> tuple[np.ndarray, int, int, float | None]:
    """Decode image bytes, apply EXIF orientation transpose, and return BGR ndarray."""
    focal_35 = _extract_exif_focal_35mm(raw_bytes)
    try:
        with Image.open(io.BytesIO(raw_bytes)) as pil_img:
            pil_img = ImageOps.exif_transpose(pil_img)
            if pil_img.mode != "RGB":
                pil_img = pil_img.convert("RGB")
            rgb = np.asarray(pil_img)
            bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
            h, w = bgr.shape[:2]
            return bgr, w, h, focal_35
    except Exception:
        arr = np.frombuffer(raw_bytes, dtype=np.uint8)
        bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if bgr is None:
            raise ValueError("Unable to decode uploaded image bytes")
        h, w = bgr.shape[:2]
        return bgr, w, h, focal_35


class SessionStore:
    """Thread-safe filesystem manager for capture sessions under `data/sessions`."""

    def __init__(self, sessions_dir: Path = SESSIONS_DIR) -> None:
        self.sessions_dir = Path(sessions_dir)
        self.sessions_dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()

    def session_dir(self, session_id: str) -> Path:
        safe_id = "".join(c for c in session_id if c.isalnum() or c in ("-", "_"))
        if not safe_id or safe_id != session_id:
            raise ValueError(f"Invalid session id: {session_id!r}")
        return self.sessions_dir / safe_id

    def _meta_path(self, session_id: str) -> Path:
        return self.session_dir(session_id) / "session.json"

    def _save_locked(self, session: SessionInfo) -> SessionInfo:
        sdir = self.session_dir(session.id)
        (sdir / "shots").mkdir(parents=True, exist_ok=True)
        (sdir / "outputs").mkdir(parents=True, exist_ok=True)
        session.updated_at = _now_iso()
        session.has_panorama = (sdir / "outputs" / "panorama.jpg").exists()
        session.has_preview = (sdir / "outputs" / "preview.jpg").exists()
        session.has_seams_overlay = (sdir / "outputs" / "seams_overlay.jpg").exists()
        self._meta_path(session.id).write_text(session.model_dump_json(indent=2), encoding="utf-8")
        return session

    def create_session(
        self,
        title: str = "Untitled 360° Session",
        plan_id: str = "swivel_12",
        tour_id: str | None = None,
        spot_id: str | None = None,
        spot_code: str | None = None,
        spot_label: str | None = None,
    ) -> SessionInfo:
        if plan_id not in CAPTURE_PLANS:
            plan_id = "swivel_12"
        with self._lock:
            sid = uuid.uuid4().hex[:10]
            now = _now_iso()
            session = SessionInfo(
                id=sid,
                title=title.strip() or "Untitled 360° Session",
                plan_id=plan_id,
                tour_id=tour_id,
                spot_id=spot_id,
                spot_code=spot_code,
                spot_label=spot_label,
                status="capturing",
                created_at=now,
                updated_at=now,
                shots=[],
                progress=StitchProgress(status="idle", stage="idle", percent=0, updated_at=now),
            )
            return self._save_locked(session)

    def get_session(self, session_id: str) -> SessionInfo | None:
        with self._lock:
            try:
                mpath = self._meta_path(session_id)
            except ValueError:
                return None
            if not mpath.exists():
                return None
            data = json.loads(mpath.read_text(encoding="utf-8"))
            session = SessionInfo.model_validate(data)
            sdir = self.session_dir(session_id)
            session.has_panorama = (sdir / "outputs" / "panorama.jpg").exists()
            session.has_preview = (sdir / "outputs" / "preview.jpg").exists()
            session.has_seams_overlay = (sdir / "outputs" / "seams_overlay.jpg").exists()
            return session

    def list_sessions(self) -> list[SessionInfo]:
        with self._lock:
            sessions: list[SessionInfo] = []
            if not self.sessions_dir.exists():
                return sessions
            for entry in self.sessions_dir.iterdir():
                if entry.is_dir() and (entry / "session.json").exists():
                    s = self.get_session(entry.name)
                    if s is not None:
                        sessions.append(s)
            sessions.sort(key=lambda s: s.updated_at, reverse=True)
            return sessions

    def update_session(self, session: SessionInfo) -> SessionInfo:
        with self._lock:
            return self._save_locked(session)

    def delete_session(self, session_id: str) -> bool:
        with self._lock:
            try:
                sdir = self.session_dir(session_id)
            except ValueError:
                return False
            if not sdir.exists():
                return False
            shutil.rmtree(sdir, ignore_errors=True)
            return True

    def add_shot(self, session_id: str, raw_bytes: bytes, meta: ShotMeta) -> ShotRecord:
        bgr, w, h, focal_35 = _decode_and_normalize_image(raw_bytes)
        shot_id = f"shot_{uuid.uuid4().hex[:8]}"
        filename = f"{shot_id}.jpg"
        thumb_filename = f"{shot_id}_thumb.jpg"

        with self._lock:
            session = self.get_session(session_id)
            if session is None:
                raise KeyError(f"Session not found: {session_id}")
            sdir = self.session_dir(session_id)
            shots_dir = sdir / "shots"
            shots_dir.mkdir(parents=True, exist_ok=True)

            # Save full-res normalized JPEG (keeps EXIF rotation baked cleanly into pixels)
            cv2.imwrite(
                str(shots_dir / filename),
                bgr,
                [cv2.IMWRITE_JPEG_QUALITY, 94],
            )
            # Save fast gallery thumbnail
            scale = min(1.0, 320.0 / max(w, h))
            tw, th = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
            thumb = cv2.resize(bgr, (tw, th), interpolation=cv2.INTER_AREA)
            cv2.imwrite(str(shots_dir / thumb_filename), thumb, [cv2.IMWRITE_JPEG_QUALITY, 82])

            idx = meta.index if meta.index is not None else len(session.shots)
            if meta.focal_35mm is None and focal_35 is not None:
                meta.focal_35mm = focal_35
            meta.index = idx
            meta.width = w
            meta.height = h
            if meta.yaw is not None and meta.pitch is not None:
                meta.has_gyro = True

            record = ShotRecord(
                id=shot_id,
                index=idx,
                filename=filename,
                thumb_filename=thumb_filename,
                width=w,
                height=h,
                meta=meta,
                created_at=_now_iso(),
            )
            session.shots.append(record)
            session.shots.sort(key=lambda s: s.index)
            self._save_locked(session)
            return record

    def delete_shot(self, session_id: str, shot_id: str) -> SessionInfo | None:
        with self._lock:
            session = self.get_session(session_id)
            if session is None:
                return None
            shots_dir = self.session_dir(session_id) / "shots"
            remaining: list[ShotRecord] = []
            removed = False
            for shot in session.shots:
                if shot.id == shot_id:
                    removed = True
                    (shots_dir / shot.filename).unlink(missing_ok=True)
                    (shots_dir / shot.thumb_filename).unlink(missing_ok=True)
                else:
                    remaining.append(shot)
            if not removed:
                return session
            for i, shot in enumerate(remaining):
                shot.index = i
            session.shots = remaining
            return self._save_locked(session)

    def set_progress(
        self,
        session_id: str,
        status: str,
        stage: str,
        percent: int,
        message: str,
        diagnostics: StitchDiagnostics | None = None,
    ) -> SessionInfo | None:
        with self._lock:
            session = self.get_session(session_id)
            if session is None:
                return None
            now = _now_iso()
            session.progress = StitchProgress(
                status=status,  # type: ignore[arg-type]
                stage=stage,
                percent=max(0, min(100, int(percent))),
                message=message,
                updated_at=now,
            )
            if status == "running":
                session.status = "stitching"
            elif status == "completed":
                session.status = "completed"
                if diagnostics is not None:
                    session.diagnostics = diagnostics
            elif status == "failed":
                session.status = "failed"
            return self._save_locked(session)
