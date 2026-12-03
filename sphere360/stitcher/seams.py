"""Periodic 360° wraparound GraphCut/DP seam finder and seam inspector renderer."""

from __future__ import annotations

import math

import cv2
import numpy as np


def _choose_equatorial_anchor_x(valid_masks: list[np.ndarray]) -> int:
    """Pick a horizontal column inside the middle of the best equator-covering image."""
    h, w = valid_masks[0].shape
    mid_y0, mid_y1 = h // 3, (2 * h) // 3
    best_score = -1
    best_mask = valid_masks[0]
    for m in valid_masks:
        score = int(np.count_nonzero(m[mid_y0:mid_y1] > 128))
        if score > best_score:
            best_score = score
            best_mask = m
    if best_score <= 0:
        best_mask = max(valid_masks, key=lambda m: int(np.count_nonzero(m > 128)))

    col_counts = (best_mask > 128).sum(axis=0).astype(np.float64)
    if np.sum(col_counts) <= 0:
        return w // 2
    angles = (np.arange(w, dtype=np.float64) + 0.5) / w * 2.0 * math.pi
    mean_ang = math.atan2(
        float(np.sum(col_counts * np.sin(angles))),
        float(np.sum(col_counts * np.cos(angles))),
    )
    return int(round(((mean_ang % (2.0 * math.pi)) / (2.0 * math.pi)) * w)) % w


def _voronoi_distance_owner(valid_masks: list[np.ndarray]) -> np.ndarray:
    """Fallback owner map selecting for each pixel the image furthest from its boundary."""
    h, w = valid_masks[0].shape
    best_dist = np.full((h, w), -1.0, dtype=np.float32)
    owner = np.full((h, w), -1, dtype=np.int32)
    for idx, mask in enumerate(valid_masks):
        m_bin = (mask > 128).astype(np.uint8)
        if not np.any(m_bin):
            continue
        # Wrap horizontally so edges at x=0/W-1 aren't penalized
        pad = min(w // 2, 64)
        padded = np.pad(m_bin, ((0, 0), (pad, pad)), mode="wrap")
        dist = cv2.distanceTransform(padded, cv2.DIST_L2, 3)[:, pad:-pad]
        better = (m_bin > 0) & (dist > best_dist)
        owner[better] = idx
        best_dist[better] = dist[better]
    return owner


def find_periodic_seams(
    warped_small_imgs: list[np.ndarray],
    valid_small_masks: list[np.ndarray],
    method: str = "graphcut",
) -> np.ndarray:
    """Find globally consistent seam ownership map (H, W) int32 in {-1, 0..N-1}.

    Shifts the strongest image's center to the outer cut boundary and solves seams
    on a doubled periodic [0, 2W) canvas so x=0 and x=W-1 are seamlessly unified.
    """
    n = len(warped_small_imgs)
    h, w = valid_small_masks[0].shape
    if n == 0:
        return np.full((h, w), -1, dtype=np.int32)
    if n == 1:
        return np.where(valid_small_masks[0] > 128, 0, -1).astype(np.int32)

    if method == "voronoi":
        return _voronoi_distance_owner(valid_small_masks)

    # For high-overlap rings (> 2.2x coverage), trim outer ~5% frame margins during seam search
    # so seams lie inside the sharp distortion-free lens interior rather than riding frame borders.
    any_valid_pre = np.zeros((h, w), dtype=bool)
    total_valid_px = 0
    mean_width_px = 0
    for m in valid_small_masks:
        mb = m > 128
        any_valid_pre |= mb
        cnt = int(np.count_nonzero(mb))
        total_valid_px += cnt
        cols = np.where(np.any(mb, axis=0))[0]
        if len(cols) > 0:
            mean_width_px += int(cols[-1] - cols[0] + 1)
    mean_width_px = mean_width_px // max(1, len(valid_small_masks))
    avg_overlap = float(total_valid_px) / max(1.0, float(np.count_nonzero(any_valid_pre)))

    seam_masks = valid_small_masks
    if avg_overlap > 2.2 and mean_width_px > 40:
        margin_px = max(3, min(18, int(round(mean_width_px * 0.05))))
        ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * margin_px + 1, 2 * margin_px + 1))
        pad_m = margin_px + 2
        eroded_list: list[np.ndarray] = []
        any_eroded = np.zeros((h, w), dtype=bool)
        for m in valid_small_masks:
            mp = np.pad(m, ((0, 0), (pad_m, pad_m)), mode="wrap")
            er = cv2.erode(mp, ker, iterations=1)[:, pad_m:-pad_m]
            eroded_list.append(er)
            any_eroded |= er > 128
        # Restore original valid mask wherever ALL eroded masks left a hole
        uncovered = any_valid_pre & (~any_eroded)
        if np.any(uncovered):
            seam_masks = [
                np.where(uncovered & (orig > 128), np.uint8(255), er)
                for orig, er in zip(valid_small_masks, eroded_list)
            ]
        else:
            seam_masks = eroded_list

    anchor_cx = _choose_equatorial_anchor_x(seam_masks)
    # Roll so anchor_cx moves to w // 2; then in [0, 2w), slice [w//2, w//2 + w)
    # has both boundaries x=w//2 and x=w+w//2 right inside the anchor image!
    shift = (w // 2) - anchor_cx

    rolled_imgs = [np.roll(img, shift, axis=1) for img in warped_small_imgs]
    rolled_masks = [np.roll(m, shift, axis=1) for m in seam_masks]

    # Build tight connected-component tiles on the doubled [0, 2w) periodic canvas
    tiles_img: list[cv2.UMat] = []
    tiles_mask: list[cv2.UMat] = []
    tiles_corner: list[tuple[int, int]] = []
    tiles_src: list[int] = []

    for src_idx, (img_r, mask_r) in enumerate(zip(rolled_imgs, rolled_masks)):
        img_2w = np.hstack([img_r, img_r])
        mask_2w = np.hstack([mask_r, mask_r])
        bin_2w = (mask_2w > 128).astype(np.uint8)
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(bin_2w, connectivity=8)
        for lbl in range(1, num_labels):
            x, y, bw, bh, area = [int(v) for v in stats[lbl]]
            if area < 64 or bw < 4 or bh < 4:
                continue
            comp_mask = np.where(labels[y : y + bh, x : x + bw] == lbl, np.uint8(255), np.uint8(0))
            comp_img = img_2w[y : y + bh, x : x + bw].astype(np.float32)
            tiles_img.append(cv2.UMat(comp_img))
            tiles_mask.append(cv2.UMat(comp_mask))
            tiles_corner.append((x, y))
            tiles_src.append(src_idx)

    owner_rolled: np.ndarray | None = None
    x_start = w // 2
    if len(tiles_img) >= 2:
        try:
            if method == "dp":
                finder = cv2.detail.DpSeamFinder("COLOR_GRAD")
            else:
                finder = cv2.detail.GraphCutSeamFinder("COST_COLOR_GRAD")
            res_masks = finder.find(tiles_img, tiles_corner, tiles_mask)
            # OpenCV 4.14 returns updated masks tuple (and/or updates in-place)
            out_masks = res_masks if isinstance(res_masks, (tuple, list)) and len(res_masks) == len(tiles_mask) else tiles_mask

            owner_2w = np.full((h, 2 * w), -1, dtype=np.int32)
            for src_idx, (cx, cy), um in zip(tiles_src, tiles_corner, out_masks):
                m_arr = um.get()
                mh, mw = m_arr.shape
                patch = owner_2w[cy : cy + mh, cx : cx + mw]
                sel = m_arr > 0
                patch[sel] = src_idx

            owner_rolled = owner_2w[:, x_start : x_start + w].copy()
        except Exception:
            owner_rolled = None

    if owner_rolled is None:
        return _voronoi_distance_owner(valid_small_masks)

    owner = np.roll(owner_rolled, x_start - shift, axis=1)

    # Guarantee invariant: every owned pixel must actually be valid in its owner's mask
    for idx, mask in enumerate(valid_small_masks):
        bad = (owner == idx) & (mask <= 128)
        if np.any(bad):
            owner[bad] = -1

    # Fill any tiny uncovered valid pixels via Voronoi fallback
    any_valid = np.zeros((h, w), dtype=bool)
    for m in valid_small_masks:
        any_valid |= m > 128
    missing = any_valid & (owner < 0)
    if np.any(missing):
        vor = _voronoi_distance_owner(valid_small_masks)
        owner[missing] = vor[missing]

    return owner


def render_seam_overlay(pano_bgr: np.ndarray, owner_small: np.ndarray) -> np.ndarray:
    """Create a seam inspection image showing per-shot tinted zones and crisp seam lines."""
    h, w = pano_bgr.shape[:2]
    owner_full = cv2.resize(owner_small.astype(np.int32), (w, h), interpolation=cv2.INTER_NEAREST)

    # Distinct pastel palette in BGR
    palette = np.array(
        [
            [235, 165, 65],
            [110, 210, 120],
            [90, 150, 245],
            [210, 110, 230],
            [80, 220, 230],
            [150, 120, 250],
            [170, 225, 95],
            [240, 135, 165],
        ],
        dtype=np.float32,
    )

    valid = owner_full >= 0
    tint = np.zeros((h, w, 3), dtype=np.float32)
    if np.any(valid):
        idx = np.clip(owner_full[valid], 0, 1024) % len(palette)
        tint[valid] = palette[idx]

    base = pano_bgr.astype(np.float32)
    overlay = np.where(valid[..., None], 0.68 * base + 0.32 * tint, base)

    # Detect seam boundaries horizontally (with circular wrap!) and vertically
    right = np.roll(owner_full, -1, axis=1)
    down = np.roll(owner_full, -1, axis=0)
    seam_h = (owner_full != right) & (owner_full >= 0) & (right >= 0)
    seam_v = (owner_full != down) & (owner_full >= 0) & (down >= 0)
    seam_v[-1, :] = False
    seam = seam_h | seam_v
    if np.any(seam):
        seam_u8 = cv2.dilate(seam.astype(np.uint8) * 255, np.ones((3, 3), np.uint8), iterations=1)
        overlay[seam_u8 > 0] = np.array([60.0, 255.0, 235.0], dtype=np.float32)

    return np.clip(overlay, 0, 255).astype(np.uint8)
