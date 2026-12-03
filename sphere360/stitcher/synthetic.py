"""Synthetic 3D room equirectangular generator & realistic swivel-chair camera simulator."""

from __future__ import annotations

import math
from pathlib import Path

import cv2
import numpy as np

from sphere360.config import CAPTURE_PLANS
from sphere360.models import ShotMeta
from sphere360.stitcher.geometry import equirect_rays, rotation_from_ypr


def generate_synthetic_equirect_room(w: int = 4096, h: int = 2048) -> np.ndarray:
    """Render a high-detail 3D indoor room equirectangular panorama with distinct walls.

    Ray-casts an exact 3D box room (floor, ceiling, 4 distinct architectural walls with
    framed paintings, windows, bookshelves, clocks, plants, and rich textures) so every
    orientation has genuine, unique SIFT keypoints and clear 360° visual continuity.
    """
    rays = equirect_rays(w, h)
    dx = rays[..., 0]
    dy = rays[..., 1]  # -Y up (ceiling), +Y down (floor)
    dz = rays[..., 2]

    # Room box dimensions: X in [-4.5, 4.5], Y in [-1.8, 1.5], Z in [-4.5, 4.5]
    wx, y_ceil, y_floor, wz = 4.5, -1.8, 1.5, 4.5
    eps = 1e-6

    tx = np.where(np.abs(dx) > eps, np.where(dx > 0, wx / dx, -wx / dx), 1e9)
    ty = np.where(np.abs(dy) > eps, np.where(dy > 0, y_floor / dy, y_ceil / dy), 1e9)
    tz = np.where(np.abs(dz) > eps, np.where(dz > 0, wz / dz, -wz / dz), 1e9)

    t = np.minimum(tx, np.minimum(ty, tz))
    px = t * dx
    py = t * dy
    pz = t * dz

    img = np.zeros((h, w, 3), dtype=np.float32)

    is_x = (t == tx)
    is_y = (t == ty) & (~is_x)
    is_z = (~is_x) & (~is_y)

    # 1. Floor (Y = +1.5): warm oak wood planks with subtle grain & Persian-style center rug
    floor_mask = is_y & (dy > 0)
    if np.any(floor_mask):
        fx = px[floor_mask]
        fz = pz[floor_mask]
        plank_idx = np.floor(fx * 2.2)
        plank_frac = (fx * 2.2) - plank_idx
        plank_z_seam = np.abs(((fz * 0.65 + (plank_idx % 3) * 0.33) % 1.0) - 0.5) < 0.012
        seam = (plank_frac < 0.03) | (plank_frac > 0.97) | plank_z_seam
        grain = 0.06 * np.sin(fz * 18.0 + np.sin(fx * 5.0) * 2.0) + 0.04 * np.sin(fx * 41.0 + plank_idx)
        tone = ((plank_idx * 37.0) % 5.0) * 0.025
        # BGR warm oak
        b = 0.22 + tone + grain
        g = 0.36 + tone + grain * 1.1
        r = 0.52 + tone + grain * 1.2
        b = np.where(seam, 0.10, b)
        g = np.where(seam, 0.16, g)
        r = np.where(seam, 0.24, r)

        # Center woven rug
        in_rug = (np.abs(fx) < 2.1) & (np.abs(fz) < 1.6)
        border = in_rug & ((np.abs(fx) > 1.85) | (np.abs(fz) > 1.35))
        medallion = in_rug & ((fx * fx + fz * fz) < 0.65)
        weave = 0.03 * np.sin(fx * 35.0) * np.sin(fz * 35.0)
        b = np.where(in_rug, 0.25 + weave, b)
        g = np.where(in_rug, 0.22 + weave, g)
        r = np.where(in_rug, 0.55 + weave, r)
        b = np.where(border, 0.45 + weave, b)
        g = np.where(border, 0.38 + weave, g)
        r = np.where(border, 0.22 + weave, r)
        b = np.where(medallion, 0.42 + weave, b)
        g = np.where(medallion, 0.45 + weave, g)
        r = np.where(medallion, 0.68 + weave, r)

        img[floor_mask] = np.stack([b, g, r], axis=-1)

    # 2. Ceiling (Y = -1.8): warm plaster + timber beams + central skylight
    ceil_mask = is_y & (dy <= 0)
    if np.any(ceil_mask):
        cx = px[ceil_mask]
        cz = pz[ceil_mask]
        beam = (np.abs((cx + 0.75) % 1.5 - 0.75) < 0.09)
        skylight = (np.abs(cx) < 1.1) & (np.abs(cz) < 1.1) & (~beam)
        sky_grad = 0.88 + 0.08 * np.cos(cx * 2.0) * np.cos(cz * 2.0)
        b = np.where(beam, 0.20, np.where(skylight, 0.96, 0.78))
        g = np.where(beam, 0.28, np.where(skylight, 0.92 * sky_grad, 0.82))
        r = np.where(beam, 0.40, np.where(skylight, 0.84 * sky_grad, 0.86))
        img[ceil_mask] = np.stack([b, g, r], axis=-1)

    # Helper to paint textured architectural walls with unique artwork & features
    def paint_wall(mask: np.ndarray, u: np.ndarray, v: np.ndarray, wall_id: int) -> None:
        if not np.any(mask):
            return
        # u in [-4.5, 4.5], v = py in [-1.8, 1.5]
        # Base plaster + wainscoting lower paneling + baseboard + crown molding
        wainscot = v > 0.55
        baseboard = v > 1.34
        crown = v < -1.66
        panel_rib = wainscot & (~baseboard) & (np.abs(((u + 0.35) % 0.7) - 0.35) < 0.04)

        # Distinct subtle wall hues per direction (North/East/South/West)
        tints = [
            (0.76, 0.78, 0.80),  # +Z front: warm gallery ivory
            (0.79, 0.74, 0.68),  # +X right: soft sage-slate
            (0.70, 0.75, 0.82),  # -Z back: sunlit sandstone
            (0.77, 0.73, 0.77),  # -X left: studio mist
        ]
        tb, tg, tr = tints[wall_id]
        tex = 0.015 * np.sin(u * 23.0 + v * 17.0) + 0.01 * np.cos(u * 53.0 - v * 31.0)
        b = np.full_like(u, tb) + tex
        g = np.full_like(u, tg) + tex
        r = np.full_like(u, tr) + tex

        # Wainscot & trim
        b = np.where(wainscot, 0.62 + tex * 0.5, b)
        g = np.where(wainscot, 0.64 + tex * 0.5, g)
        r = np.where(wainscot, 0.67 + tex * 0.5, r)
        b = np.where(panel_rib | baseboard | crown, 0.86, b)
        g = np.where(panel_rib | baseboard | crown, 0.88, g)
        r = np.where(panel_rib | baseboard | crown, 0.90, r)

        if wall_id == 0:  # +Z wall (Center x=W/2): Bright Window + Geometric Gallery Paintings
            # Large panoramic window on left half (u in [-2.6, -0.4], v in [-1.1, 0.45])
            win_outer = (u > -2.75) & (u < -0.25) & (v > -1.25) & (v < 0.52)
            win_glass = (u > -2.55) & (u < -0.45) & (v > -1.05) & (v < 0.38)
            mullion = win_glass & ((np.abs(u + 1.5) < 0.04) | (np.abs(v + 0.35) < 0.04))
            horizon = v < -0.25
            hill = 0.12 * np.sin(u * 2.5) - 0.15
            sky_b = 0.96
            sky_g = 0.84 - 0.10 * np.clip(-v, 0, 1)
            sky_r = 0.65 - 0.12 * np.clip(-v, 0, 1)
            land_b, land_g, land_r = 0.32, 0.58, 0.44
            is_sky = v < hill
            b = np.where(win_outer, 0.88, b)
            g = np.where(win_outer, 0.90, g)
            r = np.where(win_outer, 0.92, r)
            b = np.where(win_glass & (~mullion), np.where(is_sky, sky_b, land_b), b)
            g = np.where(win_glass & (~mullion), np.where(is_sky, sky_g, land_g), g)
            r = np.where(win_glass & (~mullion), np.where(is_sky, sky_r, land_r), r)

            # Framed modern art on right half (u in [0.6, 2.7], v in [-1.05, 0.25])
            frame = (u > 0.55) & (u < 2.75) & (v > -1.10) & (v < 0.30)
            canvas = (u > 0.70) & (u < 2.60) & (v > -0.95) & (v < 0.15)
            art = (
                0.5 + 0.45 * np.sin((u - 1.65) * 7.0) * np.cos((v + 0.4) * 7.0),
                0.45 + 0.45 * np.cos((u - 1.1) * 5.0 + v * 4.0),
                0.55 + 0.4 * np.sin((u + v) * 9.0),
            )
            b = np.where(frame, 0.14, b)
            g = np.where(frame, 0.18, g)
            r = np.where(frame, 0.25, r)
            b = np.where(canvas, art[0], b)
            g = np.where(canvas, art[1], g)
            r = np.where(canvas, art[2], r)

        elif wall_id == 1:  # +X wall (+90 deg): Bookshelf + Wall Clock
            # Tall bookshelf u in [-2.8, -0.3], v in [-1.35, 1.30]
            shelf_box = (u > -2.85) & (u < -0.25) & (v > -1.35) & (v < 1.32)
            shelf_inner = (u > -2.72) & (u < -0.38) & (v > -1.25) & (v < 1.25)
            plank = shelf_inner & (np.abs(((v + 1.25) % 0.50) - 0.25) > 0.21)
            book_col = np.floor((u + 2.72) * 9.0)
            book_h = 0.08 + 0.11 * ((book_col * 17.0) % 3.0) / 3.0
            in_book = shelf_inner & (~plank) & (((v + 1.25) % 0.50) > book_h)
            hue = (book_col * 53.0) % 6.0
            bk_b = 0.2 + 0.55 * np.clip(np.abs(hue - 3.0) - 1.0, 0.0, 1.0)
            bk_g = 0.2 + 0.55 * np.clip(2.0 - np.abs(hue - 2.0), 0.0, 1.0)
            bk_r = 0.2 + 0.55 * np.clip(2.0 - np.abs(hue - 4.0), 0.0, 1.0)
            b = np.where(shelf_box, 0.18, b)
            g = np.where(shelf_box, 0.28, g)
            r = np.where(shelf_box, 0.42, r)
            b = np.where(shelf_inner & (~plank) & (~in_book), 0.10, b)
            g = np.where(shelf_inner & (~plank) & (~in_book), 0.13, g)
            r = np.where(shelf_inner & (~plank) & (~in_book), 0.18, r)
            b = np.where(in_book, bk_b, b)
            g = np.where(in_book, bk_g, g)
            r = np.where(in_book, bk_r, r)

            # Circular studio clock at u=1.4, v=-0.55
            rad = np.hypot(u - 1.4, v + 0.55)
            clk_rim = (rad < 0.55) & (rad >= 0.47)
            clk_face = rad < 0.47
            ang = np.arctan2(v + 0.55, u - 1.4)
            tick = clk_face & (rad > 0.36) & (np.abs(np.sin(ang * 6.0)) < 0.08)
            hand = clk_face & (((rad < 0.34) & (np.abs(ang + 0.7) < 0.06)) | ((rad < 0.24) & (np.abs(ang - 1.2) < 0.09)))
            b = np.where(clk_rim, 0.15, np.where(clk_face, 0.94, b))
            g = np.where(clk_rim, 0.18, np.where(clk_face, 0.95, g))
            r = np.where(clk_rim, 0.22, np.where(clk_face, 0.96, r))
            b = np.where(tick | hand, 0.12, b)
            g = np.where(tick | hand, 0.12, g)
            r = np.where(tick | hand, 0.15, r)

        elif wall_id == 2:  # -Z wall (0°/360° wrap seam!): Doorway + Triptych Posters
            # Notice x=0 and x=W-1 lie right along u=0 on this wall!
            # Wooden door centered near u = 0 (straddles 0°/360°!) so wrap continuity is visually testable!
            door_frame = (u > -0.78) & (u < 0.78) & (v > -1.18) & (v < 1.35)
            door_leaf = (u > -0.66) & (u < 0.66) & (v > -1.06) & (v < 1.35)
            door_panel = door_leaf & (np.abs(u) < 0.46) & (np.abs(u) > 0.08) & (np.abs(v + 0.1) < 0.72)
            knob = np.hypot(u - 0.50, v - 0.22) < 0.06
            b = np.where(door_frame, 0.88, b)
            g = np.where(door_frame, 0.90, g)
            r = np.where(door_frame, 0.92, r)
            b = np.where(door_leaf, 0.24, b)
            g = np.where(door_leaf, 0.38, g)
            r = np.where(door_leaf, 0.56, r)
            b = np.where(door_panel, 0.18, b)
            g = np.where(door_panel, 0.30, g)
            r = np.where(door_panel, 0.46, r)
            b = np.where(knob, 0.30, b)
            g = np.where(knob, 0.72, g)
            r = np.where(knob, 0.85, r)

            # Colorful geometric posters on left & right of doorway
            for px0, sgn in [(-2.3, 1.0), (2.3, -1.0)]:
                pf = (np.abs(u - px0) < 0.75) & (v > -1.0) & (v < 0.25)
                pc = (np.abs(u - px0) < 0.65) & (v > -0.9) & (v < 0.15)
                pat = 0.5 + 0.45 * np.sin((u - px0) * 10.0 * sgn) * np.sin((v + 0.4) * 10.0)
                b = np.where(pf, 0.15, b)
                g = np.where(pf, 0.15, g)
                r = np.where(pf, 0.18, r)
                b = np.where(pc, np.clip(0.3 + 0.6 * pat, 0, 1), b)
                g = np.where(pc, np.clip(0.75 - 0.4 * pat, 0, 1), g)
                r = np.where(pc, np.clip(0.85 * (1.0 - 0.5 * pat), 0, 1), r)

        elif wall_id == 3:  # -X wall (-90 deg): Credenza + Wall Sconces + Feature Map
            # Feature grid artwork (great for SIFT!)
            mf = (u > -2.2) & (u < 2.2) & (v > -1.15) & (v < 0.22)
            mc = (u > -2.05) & (u < 2.05) & (v > -1.00) & (v < 0.08)
            checker = ((np.floor(u * 6.0) + np.floor(v * 6.0)) % 2.0) > 0.5
            wave = np.sin(u * 4.5 + np.cos(v * 5.0) * 1.5)
            b = np.where(mf, 0.16, b)
            g = np.where(mf, 0.20, g)
            r = np.where(mf, 0.24, r)
            b = np.where(mc, np.where(checker, 0.65 + 0.25 * wave, 0.30), b)
            g = np.where(mc, np.where(checker, 0.52, 0.70 + 0.2 * wave), g)
            r = np.where(mc, np.where(checker, 0.32, 0.82 - 0.2 * wave), r)

            # Walnut credenza below
            cred = (u > -2.0) & (u < 2.0) & (v > 0.52) & (v < 1.36)
            seam_c = cred & (np.abs(((u + 2.0) % 1.0) - 0.5) > 0.48)
            b = np.where(cred, np.where(seam_c, 0.10, 0.17), b)
            g = np.where(cred, np.where(seam_c, 0.15, 0.27), g)
            r = np.where(cred, np.where(seam_c, 0.22, 0.42), r)

        img[mask] = np.stack([b, g, r], axis=-1)

    paint_wall(is_z & (dz >= 0), px[is_z & (dz >= 0)], py[is_z & (dz >= 0)], 0)
    paint_wall(is_x & (dx >= 0), pz[is_x & (dx >= 0)], py[is_x & (dx >= 0)], 1)
    paint_wall(is_z & (dz < 0), -px[is_z & (dz < 0)], py[is_z & (dz < 0)], 2)
    paint_wall(is_x & (dx < 0), -pz[is_x & (dx < 0)], py[is_x & (dx < 0)], 3)

    # Subtle radial lighting falloff in corners + soft ambient occlusion near floor/ceiling
    ao = 1.0 - 0.14 * np.exp(-np.abs(py - y_floor) * 3.0) - 0.10 * np.exp(-np.abs(py - y_ceil) * 3.0)
    img *= ao[..., None]
    return np.clip(img * 255.0 + 0.5, 0, 255).astype(np.uint8)


def _sample_equirect_with_camera(
    pano_bgr: np.ndarray,
    R_cam_to_world: np.ndarray,
    img_w: int,
    img_h: int,
    f_px: float,
    k1: float,
) -> np.ndarray:
    """Render a camera perspective photo from an equirectangular world panorama.

    Applies forward radial distortion r_d = r_u * (1 + k1 * r_u^2) so the simulated
    camera exhibits realistic barrel distortion that our bundle adjuster must recover.
    """
    ph, pw = pano_bgr.shape[:2]
    cx = 0.5 * (img_w - 1.0)
    cy = 0.5 * (img_h - 1.0)

    uu, vv = np.meshgrid(
        np.arange(img_w, dtype=np.float64),
        np.arange(img_h, dtype=np.float64),
    )
    xd = (uu - cx) / f_px
    yd = (vv - cy) / f_px

    if abs(k1) > 1e-9:
        rd = np.hypot(xd, yd)
        ru = rd.copy()
        for _ in range(5):
            r2 = ru * ru
            denom = np.maximum(1e-4, 1.0 + 3.0 * k1 * r2)
            ru = np.maximum(0.0, ru - (ru * (1.0 + k1 * r2) - rd) / denom)
        scale = np.where(rd > 1e-12, ru / np.maximum(rd, 1e-12), 1.0)
        xu = xd * scale
        yu = yd * scale
    else:
        xu, yu = xd, yd

    rays_c = np.stack([xu, yu, np.ones_like(xu)], axis=-1)
    rays_c /= np.linalg.norm(rays_c, axis=-1, keepdims=True)
    rays_w = rays_c @ R_cam_to_world.T

    lon = np.arctan2(rays_w[..., 0], rays_w[..., 2])  # [-pi, pi]
    lat = np.arcsin(np.clip(-rays_w[..., 1], -1.0, 1.0))  # [-pi/2, pi/2]

    map_x = ((lon / (2.0 * math.pi) + 0.5) * pw - 0.5).astype(np.float32)
    map_y = ((0.5 - lat / math.pi) * ph - 0.5).astype(np.float32)
    map_x = np.mod(map_x, float(pw))

    # Pad horizontally with wrap for seamless sampling across +/-180
    pad = 8
    pano_pad = np.pad(pano_bgr, ((0, 0), (pad, pad), (0, 0)), mode="wrap")
    return cv2.remap(pano_pad, map_x + pad, map_y, interpolation=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)


def render_synthetic_capture_set(
    plan_id: str = "swivel_12",
    out_dir: Path | None = None,
    img_w: int = 900,
    img_h: int = 1200,
    fov_h_deg: float = 64.0,
    k1: float = -0.10,
    add_exposure_drift: bool = True,
    add_vignette: bool = True,
    gyro_noise_deg: float = 2.0,
    blank_shot_index: int | None = None,
    seed: int = 42,
) -> tuple[list[tuple[np.ndarray, ShotMeta]], dict[str, float]]:
    """Generate a realistic swivel-chair photo sequence + noisy gyro telemetry.

    Returns (list of (bgr_image, ShotMeta), ground_truth dict).
    """
    rng = np.random.default_rng(seed)
    plan = CAPTURE_PLANS.get(plan_id, CAPTURE_PLANS["swivel_12"])
    targets: list[dict[str, object]] = plan["targets"]  # type: ignore[assignment]

    pano = generate_synthetic_equirect_room(4096, 2048)
    f_true = 0.5 * img_w / math.tan(math.radians(fov_h_deg * 0.5))

    # Precompute smooth radial vignette falloff
    if add_vignette:
        uu, vv = np.meshgrid(
            (np.arange(img_w, dtype=np.float32) - 0.5 * img_w) / (0.5 * img_w),
            (np.arange(img_h, dtype=np.float32) - 0.5 * img_h) / (0.5 * img_h),
        )
        r2_v = (uu * uu + vv * vv) * 0.5
        vignette = (1.0 - 0.16 * r2_v)[..., None]
    else:
        vignette = None

    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)

    shots: list[tuple[np.ndarray, ShotMeta]] = []
    for idx, tgt in enumerate(targets):
        # Simulate slight human hand jitter around target
        true_yaw = float(tgt["yaw"]) + float(rng.normal(0.0, 1.8))  # type: ignore[arg-type]
        true_pitch = float(np.clip(float(tgt["pitch"]) + float(rng.normal(0.0, 1.4)), -89.5, 89.5))  # type: ignore[arg-type]
        true_roll = float(rng.normal(0.0, 1.5))

        R_true = rotation_from_ypr(true_yaw, true_pitch, true_roll)
        shot_bgr = _sample_equirect_with_camera(pano, R_true, img_w, img_h, f_true, k1)

        if blank_shot_index is not None and idx == blank_shot_index:
            # Completely featureless painted drywall
            shot_bgr[:] = np.array([196, 202, 208], dtype=np.uint8)

        if vignette is not None or add_exposure_drift:
            lin = np.power(shot_bgr.astype(np.float32) / 255.0, 2.2)
            if vignette is not None:
                lin *= vignette
            if add_exposure_drift:
                # Simulate phone auto-exposure & auto-white-balance shifting per angle
                ev_mult = math.exp(0.24 * math.sin(math.radians(true_yaw)) + float(rng.normal(0.0, 0.06)))
                wb_shift = np.array(
                    [
                        1.0 + 0.08 * math.cos(math.radians(true_yaw)),
                        1.0,
                        1.0 - 0.08 * math.cos(math.radians(true_yaw)),
                    ],
                    dtype=np.float32,
                )
                lin *= ev_mult * wb_shift.reshape(1, 1, 3)
            shot_bgr = np.clip(np.power(np.clip(lin, 0.0, 1.0), 1.0 / 2.2) * 255.0 + 0.5, 0, 255).astype(
                np.uint8
            )

        # Noisy reported gyro reading (simulating magnetometer/gyro drift)
        rep_yaw = (true_yaw + float(rng.normal(0.0, gyro_noise_deg))) % 360.0
        rep_pitch = float(np.clip(true_pitch + float(rng.normal(0.0, gyro_noise_deg * 0.5)), -90.0, 90.0))
        rep_roll = float(true_roll + float(rng.normal(0.0, gyro_noise_deg * 0.5)))

        meta = ShotMeta(
            index=idx,
            target_index=int(tgt["index"]),  # type: ignore[arg-type]
            yaw=round(rep_yaw, 2),
            pitch=round(rep_pitch, 2),
            roll=round(rep_roll, 2),
            fov_h_deg=fov_h_deg,
            has_gyro=True,
            width=img_w,
            height=img_h,
        )
        if out_dir is not None:
            cv2.imwrite(str(out_dir / f"shot_{idx:02d}.jpg"), shot_bgr, [cv2.IMWRITE_JPEG_QUALITY, 94])
        shots.append((shot_bgr, meta))

    gt = {
        "f_true_px": f_true,
        "fov_h_deg": fov_h_deg,
        "k1": k1,
        "img_w": float(img_w),
        "img_h": float(img_h),
    }
    return shots, gt
