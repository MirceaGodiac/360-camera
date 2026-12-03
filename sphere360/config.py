"""Application configuration, quality presets, and capture plans."""

from __future__ import annotations

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
WEB_DIR = BASE_DIR / "web"
DATA_DIR = BASE_DIR / "data"
CERTS_DIR = DATA_DIR / "certs"
SESSIONS_DIR = DATA_DIR / "sessions"
TOURS_DIR = DATA_DIR / "tours"
ANGULAR_EXPORT_DIR = BASE_DIR / "exports" / "angular-office-walker"

HTTP_PORT = 8080
HTTPS_PORT = 8443

QUALITY_PRESETS: dict[str, dict[str, int | str]] = {
    "fast": {"width": 2048, "height": 1024, "label": "Fast (2048×1024)"},
    "high": {"width": 4096, "height": 2048, "label": "High (4096×2048)"},
    "ultra": {"width": 8192, "height": 4096, "label": "Ultra (8192×4096)"},
    "master": {"width": 12288, "height": 6144, "label": "Master (12288×6144)"},
}


def _build_ring(
    count: int,
    pitch: float,
    ring: int,
    prefix: str,
    start_index: int = 0,
    yaw_offset: float = 0.0,
) -> list[dict[str, float | int | str]]:
    """Build evenly spaced spherical targets along one horizontal pitch ring."""
    targets: list[dict[str, float | int | str]] = []
    step = 360.0 / count
    for i in range(count):
        yaw = (i * step + yaw_offset) % 360.0
        targets.append(
            {
                "index": start_index + i,
                "yaw": round(yaw, 2),
                "pitch": round(pitch, 2),
                "ring": ring,
                "label": f"{prefix} {i + 1}/{count}",
            }
        )
    return targets


def _build_sphere_28() -> list[dict[str, float | int | str]]:
    targets = _build_ring(12, 0.0, 0, "Level", start_index=0, yaw_offset=0.0)
    targets.extend(_build_ring(8, 38.0, 1, "Up", start_index=len(targets), yaw_offset=22.5))
    targets.extend(_build_ring(8, -38.0, 2, "Down", start_index=len(targets), yaw_offset=0.0))
    return targets


def _build_sphere_30() -> list[dict[str, float | int | str]]:
    targets = _build_sphere_28()
    targets.append(
        {"index": len(targets), "yaw": 0.0, "pitch": 88.0, "ring": 3, "label": "Zenith (Top)"}
    )
    targets.append(
        {"index": len(targets) + 1, "yaw": 0.0, "pitch": -88.0, "ring": 4, "label": "Nadir (Floor)"}
    )
    return targets


CAPTURE_PLANS: dict[str, dict[str, object]] = {
    "swivel_12": {
        "id": "swivel_12",
        "name": "Swivel 360° (12 shots)",
        "description": "Fast single-ring swivel-chair spin at eye level (30° steps).",
        "recommended": True,
        "targets": _build_ring(12, 0.0, 0, "Horizon"),
    },
    "swivel_16": {
        "id": "swivel_16",
        "name": "Swivel Ultra (16 shots)",
        "description": "High-overlap single-ring spin for tight rooms (22.5° steps).",
        "recommended": False,
        "targets": _build_ring(16, 0.0, 0, "Horizon"),
    },
    "sphere_28": {
        "id": "sphere_28",
        "name": "Full Sphere (28 shots)",
        "description": "3-ring Street View capture: level (12), tilt up (8), tilt down (8).",
        "recommended": False,
        "targets": _build_sphere_28(),
    },
    "sphere_30": {
        "id": "sphere_30",
        "name": "Full Sphere + Caps (30 shots)",
        "description": "Complete 360°×180° capture including zenith ceiling and nadir floor.",
        "recommended": False,
        "targets": _build_sphere_30(),
    },
}
