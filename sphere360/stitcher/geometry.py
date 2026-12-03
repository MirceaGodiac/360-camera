"""Spherical camera geometry, exact radial distortion, and equirectangular projection."""

from __future__ import annotations

import math
from functools import lru_cache

import cv2
import numpy as np


def rotation_from_ypr(yaw_deg: float, pitch_deg: float, roll_deg: float) -> np.ndarray:
    """Build camera-to-world rotation matrix R = Ry(yaw) @ Rx(pitch) @ Rz(roll).

    World coordinates:
      +Z forward (equirect center lambda=0), +X right (lambda=+90), -Y zenith, +Y nadir.
    Camera coordinates (OpenCV):
      +Z optical axis, +X right, +Y down.
    """
    y = math.radians(yaw_deg)
    p = math.radians(pitch_deg)
    r = math.radians(roll_deg)

    cy, sy = math.cos(y), math.sin(y)
    cp, sp = math.cos(p), math.sin(p)
    cr, sr = math.cos(r), math.sin(r)

    ry = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]], dtype=np.float64)
    rx = np.array([[1.0, 0.0, 0.0], [0.0, cp, -sp], [0.0, sp, cp]], dtype=np.float64)
    rz = np.array([[cr, -sr, 0.0], [sr, cr, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    return ry @ rx @ rz


def ypr_from_rotation(R: np.ndarray) -> tuple[float, float, float]:
    """Recover (yaw_deg, pitch_deg, roll_deg) from camera-to-world R = Ry @ Rx @ Rz."""
    sp = float(np.clip(-R[1, 2], -1.0, 1.0))
    pitch = math.asin(sp)
    cp = math.cos(pitch)
    if abs(cp) > 1e-6:
        yaw = math.atan2(float(R[0, 2]), float(R[2, 2]))
        roll = math.atan2(float(R[1, 0]), float(R[1, 1]))
    else:
        roll = 0.0
        yaw = math.atan2(float(-R[2, 0]), float(R[0, 0]))
    return math.degrees(yaw), math.degrees(pitch), math.degrees(roll)


def rodrigues_to_matrix(rvec: np.ndarray) -> np.ndarray:
    R, _ = cv2.Rodrigues(np.asarray(rvec, dtype=np.float64).reshape(3, 1))
    return R


def matrix_to_rodrigues(R: np.ndarray) -> np.ndarray:
    rvec, _ = cv2.Rodrigues(np.asarray(R, dtype=np.float64).reshape(3, 3))
    return rvec.reshape(3)


def rotation_angle_deg(R_a: np.ndarray, R_b: np.ndarray) -> float:
    """Geodesic angular distance in degrees between two 3x3 rotation matrices."""
    trace = float(np.trace(R_a.T @ R_b))
    cos_theta = max(-1.0, min(1.0, 0.5 * (trace - 1.0)))
    return math.degrees(math.acos(cos_theta))


def estimate_initial_focal(
    img_w: int,
    img_h: int,
    fov_h_deg: float | None = None,
    focal_35mm: float | None = None,
) -> float:
    """Estimate initial focal length in pixels; optical EXIF takes priority over client fallback."""
    if focal_35mm is not None and 8.0 <= focal_35mm <= 200.0:
        # 35mm full-frame sensor is 36mm x 24mm (43.266mm diagonal)
        diag_px = math.hypot(img_w, img_h)
        diag_35mm = math.hypot(36.0, 24.0)
        return diag_px * (focal_35mm / diag_35mm)
    if fov_h_deg is not None and 20.0 <= fov_h_deg <= 150.0:
        return 0.5 * img_w / math.tan(math.radians(fov_h_deg * 0.5))
    # Typical smartphone main wide camera (~26mm eq -> ~63 deg HFOV in portrait, ~75 deg in landscape)
    default_hfov = 62.0 if img_h >= img_w else 74.0
    return 0.5 * img_w / math.tan(math.radians(default_hfov * 0.5))


def pixels_to_unit_rays(
    pts_xy: np.ndarray,
    cx: float,
    cy: float,
    f: float,
    k1: float = 0.0,
    k2: float = 0.0,
) -> np.ndarray:
    """Unproject distorted image points (N, 2) to camera-frame unit rays (N, 3).

    Inverts forward distortion r_d = r_u * (1 + k1 * r_u^2 + k2 * r_u^4) via 6 Newton steps.
    """
    pts = np.asarray(pts_xy, dtype=np.float64)
    xd = (pts[:, 0] - cx) / f
    yd = (pts[:, 1] - cy) / f

    if abs(k1) > 1e-9 or abs(k2) > 1e-9:
        rd = np.hypot(xd, yd)
        ru = rd.copy()
        ru_cap = np.maximum(3.0, rd * 3.0)
        for _ in range(6):
            r2 = ru * ru
            r4 = r2 * r2
            denom = np.maximum(1e-4, 1.0 + 3.0 * k1 * r2 + 5.0 * k2 * r4)
            step = (ru * (1.0 + k1 * r2 + k2 * r4) - rd) / denom
            ru = np.clip(ru - step, 0.0, ru_cap)
        scale = np.where(rd > 1e-12, ru / np.maximum(rd, 1e-12), 1.0)
        xu = xd * scale
        yu = yd * scale
    else:
        xu = xd
        yu = yd

    rays = np.stack([xu, yu, np.ones_like(xu)], axis=-1)
    norms = np.linalg.norm(rays, axis=-1, keepdims=True)
    return rays / np.maximum(norms, 1e-12)


@lru_cache(maxsize=8)
def equirect_rays(out_w: int, out_h: int) -> np.ndarray:
    """Precompute unit world rays (out_h, out_w, 3) for a 2:1 equirectangular canvas."""
    xs = (np.arange(out_w, dtype=np.float32) + 0.5) / float(out_w)
    ys = (np.arange(out_h, dtype=np.float32) + 0.5) / float(out_h)

    lon = (xs - 0.5) * (2.0 * np.pi)
    lat = (0.5 - ys) * np.pi

    cos_lon = np.cos(lon)[None, :]
    sin_lon = np.sin(lon)[None, :]
    cos_lat = np.cos(lat)[:, None]
    sin_lat = np.sin(lat)[:, None]

    rays = np.empty((out_h, out_w, 3), dtype=np.float32)
    rays[..., 0] = cos_lat * sin_lon
    rays[..., 1] = -sin_lat
    rays[..., 2] = cos_lat * cos_lon
    return rays


def warp_image_to_equirect(
    img_bgr: np.ndarray,
    R_cam_to_world: np.ndarray,
    f: float,
    k1: float,
    out_w: int,
    out_h: int,
    erode_border_px: int = 2,
    k2: float = 0.0,
    mesh_shift_uv: np.ndarray | None = None,
    flow_shift_xy: np.ndarray | None = None,
    bottom_trim_px: int = 0,
    interp: int = cv2.INTER_LANCZOS4,
) -> tuple[np.ndarray, np.ndarray]:
    """Single-pass Lanczos4 backward-warp with (k1, k2), elastic mesh, and optical flow morph.

    Returns (warped_bgr uint8, valid_mask uint8).
    """
    h_in, w_in = img_bgr.shape[:2]
    cx = 0.5 * (w_in - 1.0)
    cy = 0.5 * (h_in - 1.0)
    r_max_u = math.hypot(0.5 * w_in, 0.5 * h_in) / max(f, 1.0)
    cos_limit = math.cos(min(math.pi * 0.495, math.atan(r_max_u) + 0.12))

    rays = equirect_rays(out_w, out_h)
    opt_world = np.asarray(R_cam_to_world[:, 2], dtype=np.float32)

    coarse_dots = rays[::8, ::8] @ opt_world
    active_coarse_rows = np.where(np.any(coarse_dots >= cos_limit - 0.10, axis=1))[0]

    warped = np.zeros((out_h, out_w, 3), dtype=np.uint8)
    valid = np.zeros((out_h, out_w), dtype=np.uint8)
    if len(active_coarse_rows) == 0:
        return warped, valid

    y0 = max(0, int(active_coarse_rows[0]) * 8 - 16)
    y1 = min(out_h, int(active_coarse_rows[-1]) * 8 + 24)

    if flow_shift_xy is not None:
        fh, fw = flow_shift_xy.shape[:2]
        sx = float(out_w) / float(fw)
        sy = float(out_h) / float(fh)
        fx_grid = ((np.arange(out_w, dtype=np.float32) + 0.5) / float(out_w) * float(fw) - 0.5)[None, :]
        fy_grid = ((np.arange(y0, y1, dtype=np.float32) + 0.5) / float(out_h) * float(fh) - 0.5)[:, None]
        fx_map = np.broadcast_to(fx_grid, (y1 - y0, out_w)).astype(np.float32)
        fy_map = np.broadcast_to(fy_grid, (y1 - y0, out_w)).astype(np.float32)
        pad_f = 4
        flow_pad = np.pad(flow_shift_xy.astype(np.float32), ((0, 0), (pad_f, pad_f), (0, 0)), mode="wrap")
        flow_slice = cv2.remap(
            flow_pad,
            fx_map + float(pad_f),
            fy_map,
            interpolation=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        )
        xs = (np.arange(out_w, dtype=np.float32)[None, :] + 0.5 + flow_slice[..., 0] * sx) / float(out_w)
        ys = np.clip(
            (np.arange(y0, y1, dtype=np.float32)[:, None] + 0.5 + flow_slice[..., 1] * sy) / float(out_h),
            0.0,
            1.0,
        )
        lon = (xs - 0.5) * (2.0 * np.pi)
        lat = (0.5 - ys) * np.pi
        cos_lat = np.cos(lat)
        sub_rays = np.stack(
            [cos_lat * np.sin(lon), -np.sin(lat), cos_lat * np.cos(lon)],
            axis=-1,
        ).astype(np.float32)
    else:
        sub_rays = rays[y0:y1]

    cam_xyz = sub_rays @ np.asarray(R_cam_to_world, dtype=np.float32)
    cz = cam_xyz[..., 2]
    front = cz > 1e-4

    inv_z = np.where(front, 1.0 / np.maximum(cz, 1e-4), 0.0)
    xu = cam_xyz[..., 0] * inv_z
    yu = cam_xyz[..., 1] * inv_z
    r2 = xu * xu + yu * yu

    r2_limit = (r_max_u * 1.18) ** 2
    if k1 < -1e-6:
        r2_limit = min(r2_limit, 0.85 / (-3.0 * k1))
    in_cone = front & (r2 <= r2_limit)

    dist_scale = 1.0 + np.float32(k1) * r2 + np.float32(k2) * (r2 * r2)
    map_x = np.where(in_cone, np.float32(cx) + np.float32(f) * xu * dist_scale, -10.0).astype(
        np.float32
    )
    map_y = np.where(in_cone, np.float32(cy) + np.float32(f) * yu * dist_scale, -10.0).astype(
        np.float32
    )

    if mesh_shift_uv is not None:
        # mesh_shift_uv is (gh, gw, 2) local camera pixel shifts evaluated at normalized coords [0..w_in, 0..h_in]
        gh, gw = mesh_shift_uv.shape[:2]
        gx = np.clip(map_x / max(1.0, float(w_in - 1)), 0.0, 1.0) * float(gw - 1)
        gy = np.clip(map_y / max(1.0, float(h_in - 1)), 0.0, 1.0) * float(gh - 1)
        duv = cv2.remap(
            mesh_shift_uv.astype(np.float32),
            gx.astype(np.float32),
            gy.astype(np.float32),
            interpolation=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        )
        map_x = np.where(in_cone, map_x + duv[..., 0], -10.0)
        map_y = np.where(in_cone, map_y + duv[..., 1], -10.0)

    patch = cv2.remap(
        img_bgr,
        map_x,
        map_y,
        interpolation=interp,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0),
    )

    inside = (
        in_cone
        & (map_x >= 1.5)
        & (map_x <= w_in - 2.5)
        & (map_y >= 1.5)
        & (map_y <= h_in - 2.5 - float(max(0, bottom_trim_px)))
    )
    patch_mask = (inside.astype(np.uint8)) * 255

    if erode_border_px > 0 and np.any(patch_mask):
        k = 2 * erode_border_px + 1
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
        pad = erode_border_px + 1
        padded = np.pad(patch_mask, ((0, 0), (pad, pad)), mode="wrap")
        eroded = cv2.erode(padded, kernel, iterations=1)
        patch_mask = eroded[:, pad:-pad]

    patch[patch_mask == 0] = 0
    warped[y0:y1] = patch
    valid[y0:y1] = patch_mask
    return warped, valid
