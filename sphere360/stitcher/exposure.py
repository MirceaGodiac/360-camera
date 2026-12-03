"""Cyclic 360° per-channel RGB exposure & white-balance compensator in linear light."""

from __future__ import annotations

import cv2
import numpy as np


def solve_cyclic_rgb_gains(
    warped_small_imgs: list[np.ndarray],
    valid_small_masks: list[np.ndarray],
    min_overlap_px: int = 120,
) -> np.ndarray:
    """Solve globally consistent per-image, per-channel (BGR) linear exposure gains.

    Because overlaps are evaluated directly on the full equirectangular canvas,
    the 0°/360° wraparound pair (first <-> last) is automatically included.
    Returns float32 array of shape (N, 3) in BGR order.
    """
    n = len(warped_small_imgs)
    if n <= 1:
        return np.ones((n, 3), dtype=np.float32)

    lin_imgs = [np.power(img.astype(np.float32) / 255.0, 2.2) for img in warped_small_imgs]
    # Well-exposed pixels only (avoid crushed shadows & clipped highlights)
    well_exposed = [
        (mask > 128) & (np.max(lin, axis=2) < 0.88) & (np.min(lin, axis=2) > 0.025)
        for lin, mask in zip(lin_imgs, valid_small_masks)
    ]

    gains_bgr = np.ones((n, 3), dtype=np.float64)

    # Collect pairwise log-ratios per BGR channel
    edges: list[tuple[int, int, float, np.ndarray]] = []
    for i in range(n):
        for j in range(i + 1, n):
            ov = well_exposed[i] & well_exposed[j]
            cnt = int(np.count_nonzero(ov))
            if cnt < min_overlap_px:
                continue
            vals_i = np.maximum(lin_imgs[i][ov], 1e-4)
            vals_j = np.maximum(lin_imgs[j][ov], 1e-4)
            # d_ij = log(I_j / I_i); we want g_i + log(I_i) == g_j + log(I_j) => g_i - g_j = d_ij
            log_ratio = np.median(np.log(vals_j / vals_i), axis=0)
            weight = min(1.0, cnt / 2500.0)
            edges.append((i, j, weight, log_ratio))

    if not edges:
        return gains_bgr.astype(np.float32)

    # Solve regularized linear system per channel: A @ g = b with anchor sum(g) = 0
    alpha_reg = 0.02
    for c in range(3):
        M = np.zeros((n, n), dtype=np.float64)
        rhs = np.zeros(n, dtype=np.float64)
        for i, j, w, ratio in edges:
            d = float(ratio[c])
            M[i, i] += w
            M[j, j] += w
            M[i, j] -= w
            M[j, i] -= w
            rhs[i] += w * d
            rhs[j] -= w * d
        M += alpha_reg * np.eye(n, dtype=np.float64)
        # Enforce zero-mean log gain to preserve overall exposure brightness
        g_log, _, _, _ = np.linalg.lstsq(M, rhs, rcond=None)
        g_log -= np.mean(g_log)
        gains_bgr[:, c] = np.clip(np.exp(g_log), 0.25, 4.0)

    return gains_bgr.astype(np.float32)


def apply_exposure_gain(
    img_bgr: np.ndarray,
    gain_bgr: np.ndarray,
    valid_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Apply linear-light BGR gain with smooth photographic highlight roll-off."""
    if np.allclose(gain_bgr, 1.0, atol=1e-3):
        return img_bgr

    lin = np.power(img_bgr.astype(np.float32) / 255.0, 2.2)
    lin *= gain_bgr.reshape(1, 1, 3)

    # Smooth highlight shoulder compression above 0.78 to preserve bright window detail
    knee = 0.78
    over = lin > knee
    if np.any(over):
        excess = lin[over] - knee
        lin[over] = knee + (1.0 - knee) * (excess / (excess + (1.0 - knee)))

    srgb = np.power(np.clip(lin, 0.0, 1.0), 1.0 / 2.2)
    out = np.clip(srgb * 255.0 + 0.5, 0, 255).astype(np.uint8)
    if valid_mask is not None:
        out[valid_mask == 0] = 0
    return out


def apply_blocks_vignette_compensation(
    comp_small_imgs: list[np.ndarray],
    valid_small_masks: list[np.ndarray],
) -> tuple[list[np.ndarray], list[np.ndarray | None]]:
    """Run tight-ROI BlocksChannelsCompensator at 512x256 for fast local vignetting smoothing.

    Returns (refined_small_imgs, list of float32 multiplicative gain maps at comp_small size).
    """
    n = len(comp_small_imgs)
    if n < 2:
        return comp_small_imgs, [None] * n
    try:
        h, w = comp_small_imgs[0].shape[:2]
        work_w = min(w, 512)
        work_h = max(1, (h * work_w) // w)

        comp = cv2.detail.BlocksChannelsCompensator(16, 16, 1)
        corners: list[tuple[int, int]] = []
        u_imgs: list[cv2.UMat] = []
        u_masks: list[cv2.UMat] = []
        rois: list[tuple[int, int, int, int]] = []
        work_imgs: list[np.ndarray] = []
        work_masks: list[np.ndarray] = []
        valid_indices: list[int] = []

        for idx, (img, m) in enumerate(zip(comp_small_imgs, valid_small_masks)):
            wi = cv2.resize(img, (work_w, work_h), interpolation=cv2.INTER_AREA) if work_w != w else img
            wm = cv2.resize(m, (work_w, work_h), interpolation=cv2.INTER_NEAREST) if work_w != w else m
            work_imgs.append(wi)
            work_masks.append(wm)

            x, y, bw, bh = cv2.boundingRect((wm > 128).astype(np.uint8))
            if bw < 4 or bh < 4:
                continue
            corners.append((x, y))
            u_imgs.append(cv2.UMat(wi[y : y + bh, x : x + bw]))
            u_masks.append(cv2.UMat(wm[y : y + bh, x : x + bw]))
            rois.append((x, y, bw, bh))
            valid_indices.append(idx)

        if len(valid_indices) < 2:
            return comp_small_imgs, [None] * n

        comp.feed(corners, u_imgs, u_masks)

        refined = [img.copy() for img in comp_small_imgs]
        gain_maps: list[np.ndarray | None] = [None] * n

        for k, src_idx in enumerate(valid_indices):
            x, y, bw, bh = rois[k]
            wi = work_imgs[src_idx]
            wm = work_masks[src_idx]
            u_out = cv2.UMat(wi[y : y + bh, x : x + bw].copy())
            comp.apply(k, (x, y), u_out, u_masks[k])
            patch_after = u_out.get()
            patch_before = wi[y : y + bh, x : x + bw]
            pmask = wm[y : y + bh, x : x + bw] > 128

            ratio = np.ones((work_h, work_w, 3), dtype=np.float32)
            sub_ratio = np.where(
                pmask[..., None] & (patch_before > 6),
                patch_after.astype(np.float32) / np.maximum(patch_before.astype(np.float32), 6.0),
                1.0,
            )
            sub_ratio = np.clip(sub_ratio, 0.78, 1.28)
            ratio[y : y + bh, x : x + bw] = sub_ratio
            pad = 8
            ratio_smooth = cv2.GaussianBlur(
                np.pad(ratio, ((0, 0), (pad, pad), (0, 0)), mode="wrap"),
                (0, 0),
                sigmaX=4.0,
                sigmaY=4.0,
            )[:, pad:-pad]
            ratio_full = (
                cv2.resize(ratio_smooth, (w, h), interpolation=cv2.INTER_LINEAR)
                if work_w != w
                else ratio_smooth
            )
            gain_maps[src_idx] = ratio_full

            out_f = comp_small_imgs[src_idx].astype(np.float32) * ratio_full
            arr = np.clip(out_f + 0.5, 0, 255).astype(np.uint8)
            arr[valid_small_masks[src_idx] == 0] = 0
            refined[src_idx] = arr

        return refined, gain_maps
    except Exception:
        return comp_small_imgs, [None] * n
