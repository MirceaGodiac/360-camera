"""Non-rigid parallax elimination: Elastic Spherical Mesh Warping + Bidirectional Optical-Flow Seam Morphing."""

from __future__ import annotations

import math

import cv2
import numpy as np
from scipy.sparse import coo_matrix, csr_matrix
from scipy.sparse.linalg import spsolve

from sphere360.stitcher.features import ImageFeatures, PairMatch
from sphere360.stitcher.geometry import pixels_to_unit_rays


def _unit_rays_to_pixels(
    rays_cam: np.ndarray,
    cx: float,
    cy: float,
    f: float,
    k1: float,
    k2: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Project camera-frame rays (N, 3) to distorted pixel coords (N, 2) and front mask."""
    cz = rays_cam[:, 2]
    front = cz > 1e-4
    inv_z = np.where(front, 1.0 / np.maximum(cz, 1e-4), 0.0)
    xu = rays_cam[:, 0] * inv_z
    yu = rays_cam[:, 1] * inv_z
    r2 = xu * xu + yu * yu
    scale = 1.0 + k1 * r2 + k2 * (r2 * r2)
    u = cx + f * xu * scale
    v = cy + f * yu * scale
    return np.stack([u, v], axis=-1), front


def solve_elastic_spherical_meshes(
    features: list[ImageFeatures],
    matches: list[PairMatch],
    R_solved: list[np.ndarray],
    f_per_shot: list[float],
    k1: float,
    k2: float,
    grid_w: int = 12,
    grid_h: int = 16,
) -> list[np.ndarray]:
    """Solve smooth APAP/CPW-style local mesh warps (grid_h, grid_w, 2) per shot to absorb parallax.

    For every feature match (p_i, p_j), both rays are pulled symmetrically toward their
    spherical midpoint w_mid, while first-order gradient and biharmonic curvature
    regularizers preserve straight lines across the image.
    """
    n = len(features)
    if n == 0 or not matches:
        return [np.zeros((grid_h, grid_w, 2), dtype=np.float32) for _ in range(n)]

    per_img_obs_mid: list[list[tuple[np.ndarray, np.ndarray]]] = [[] for _ in range(n)]
    cos_outlier = math.cos(math.radians(4.5))

    for m in matches:
        fi, fj = features[m.i], features[m.j]
        cxi, cyi = 0.5 * (fi.width - 1.0), 0.5 * (fi.height - 1.0)
        cxj, cyj = 0.5 * (fj.width - 1.0), 0.5 * (fj.height - 1.0)

        ri = pixels_to_unit_rays(m.pts_i, cxi, cyi, f_per_shot[m.i], k1, k2)
        rj = pixels_to_unit_rays(m.pts_j, cxj, cyj, f_per_shot[m.j], k1, k2)
        wi = ri @ R_solved[m.i].T
        wj = rj @ R_solved[m.j].T

        dots = np.sum(wi * wj, axis=1)
        keep = dots >= cos_outlier
        if not np.any(keep):
            continue

        wi_k = wi[keep]
        wj_k = wj[keep]
        pts_i_k = m.pts_i[keep]
        pts_j_k = m.pts_j[keep]

        w_mid = wi_k + wj_k
        w_mid /= np.maximum(np.linalg.norm(w_mid, axis=-1, keepdims=True), 1e-12)

        # Project midpoint back into camera i and camera j
        cam_i = w_mid @ R_solved[m.i]
        cam_j = w_mid @ R_solved[m.j]
        mid_i_px, front_i = _unit_rays_to_pixels(cam_i, cxi, cyi, f_per_shot[m.i], k1, k2)
        mid_j_px, front_j = _unit_rays_to_pixels(cam_j, cxj, cyj, f_per_shot[m.j], k1, k2)

        valid = front_i & front_j
        if not np.any(valid):
            continue

        # Target shift: p_obs - p_mid (in pixels) evaluated at p_mid
        delta_i = pts_i_k[valid] - mid_i_px[valid]
        delta_j = pts_j_k[valid] - mid_j_px[valid]

        max_di = 0.06 * max(fi.width, fi.height)
        max_dj = 0.06 * max(fj.width, fj.height)
        ok = (
            (np.linalg.norm(delta_i, axis=1) <= max_di)
            & (np.linalg.norm(delta_j, axis=1) <= max_dj)
        )
        if np.any(ok):
            per_img_obs_mid[m.i].append((mid_i_px[valid][ok], delta_i[ok]))
            per_img_obs_mid[m.j].append((mid_j_px[valid][ok], delta_j[ok]))

    # Build shared mesh smoothness regularization matrix once for (grid_h, grid_w)
    num_v = grid_h * grid_w
    reg_rows: list[int] = []
    reg_cols: list[int] = []
    reg_vals: list[float] = []
    rc = 0

    def vid(r: int, c: int) -> int:
        return r * grid_w + c

    w_grad = 1.6
    w_biharm = 2.4
    w_anchor = 0.08

    # First-order gradient smoothness
    for r in range(grid_h):
        for c in range(grid_w - 1):
            reg_rows.extend([rc, rc])
            reg_cols.extend([vid(r, c), vid(r, c + 1)])
            reg_vals.extend([-w_grad, w_grad])
            rc += 1
    for r in range(grid_h - 1):
        for c in range(grid_w):
            reg_rows.extend([rc, rc])
            reg_cols.extend([vid(r, c), vid(r + 1, c)])
            reg_vals.extend([-w_grad, w_grad])
            rc += 1

    # Second-order biharmonic curvature (preserves straight lines!)
    for r in range(grid_h):
        for c in range(1, grid_w - 1):
            reg_rows.extend([rc, rc, rc])
            reg_cols.extend([vid(r, c - 1), vid(r, c), vid(r, c + 1)])
            reg_vals.extend([w_biharm, -2.0 * w_biharm, w_biharm])
            rc += 1
    for r in range(1, grid_h - 1):
        for c in range(grid_w):
            reg_rows.extend([rc, rc, rc])
            reg_cols.extend([vid(r - 1, c), vid(r, c), vid(r + 1, c)])
            reg_vals.extend([w_biharm, -2.0 * w_biharm, w_biharm])
            rc += 1

    # Soft zero anchor so unconstrained poles relax smoothly back to 0
    for v in range(num_v):
        reg_rows.append(rc)
        reg_cols.append(v)
        reg_vals.append(w_anchor)
        rc += 1

    R_reg = coo_matrix((reg_vals, (reg_rows, reg_cols)), shape=(rc, num_v)).tocsr()
    RtR_reg = R_reg.T @ R_reg

    meshes: list[np.ndarray] = []
    for idx in range(n):
        chunks = per_img_obs_mid[idx]
        if not chunks:
            meshes.append(np.zeros((grid_h, grid_w, 2), dtype=np.float32))
            continue

        pts_all = np.concatenate([p for p, _ in chunks], axis=0)
        deltas_all = np.concatenate([d for _, d in chunks], axis=0)
        iw = float(features[idx].width)
        ih = float(features[idx].height)

        gx = np.clip(pts_all[:, 0] / max(1.0, iw - 1.0), 0.0, 1.0) * float(grid_w - 1)
        gy = np.clip(pts_all[:, 1] / max(1.0, ih - 1.0), 0.0, 1.0) * float(grid_h - 1)

        c0 = np.clip(np.floor(gx).astype(int), 0, grid_w - 2)
        r0 = np.clip(np.floor(gy).astype(int), 0, grid_h - 2)
        tx = gx - c0
        ty = gy - r0

        m_cnt = len(pts_all)
        w00 = (1.0 - tx) * (1.0 - ty)
        w10 = tx * (1.0 - ty)
        w01 = (1.0 - tx) * ty
        w11 = tx * ty

        rows_d = np.repeat(np.arange(m_cnt), 4)
        cols_d = np.stack(
            [r0 * grid_w + c0, r0 * grid_w + (c0 + 1), (r0 + 1) * grid_w + c0, (r0 + 1) * grid_w + (c0 + 1)],
            axis=1,
        ).ravel()
        vals_d = np.stack([w00, w10, w01, w11], axis=1).ravel()
        D = coo_matrix((vals_d, (rows_d, cols_d)), shape=(m_cnt, num_v)).tocsr()

        # Solve normal equations independently for X and Y components
        A = (D.T @ D + RtR_reg).tocsc()
        du = spsolve(A, D.T @ deltas_all[:, 0])
        dv = spsolve(A, D.T @ deltas_all[:, 1])

        max_shift_u = 0.045 * iw
        max_shift_v = 0.045 * ih
        mesh = np.stack(
            [
                np.clip(du.reshape(grid_h, grid_w), -max_shift_u, max_shift_u),
                np.clip(dv.reshape(grid_h, grid_w), -max_shift_v, max_shift_v),
            ],
            axis=-1,
        ).astype(np.float32)
        meshes.append(mesh)

    return meshes


def _circular_centroid_x(mask_bool: np.ndarray) -> int:
    h, w = mask_bool.shape
    col_sums = mask_bool.sum(axis=0).astype(np.float64)
    if np.sum(col_sums) <= 0:
        return w // 2
    angles = (np.arange(w, dtype=np.float64) + 0.5) / float(w) * 2.0 * math.pi
    ang = math.atan2(
        float(np.sum(col_sums * np.sin(angles))),
        float(np.sum(col_sums * np.cos(angles))),
    )
    return int(round(((ang % (2.0 * math.pi)) / (2.0 * math.pi)) * w)) % w


def _enhance_gray(bgr: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    return clahe.apply(gray)


def compute_optical_flow_seam_warps(
    comp_small_imgs: list[np.ndarray],
    valid_small_masks: list[np.ndarray],
    owner_small: np.ndarray,
    corridor_px: int = 56,
    max_flow_px: float = 14.0,
) -> list[np.ndarray]:
    """Compute diffeomorphic bidirectional DIS optical-flow warps along every seam corridor.

    Around every seam between adjacent shots (i, j), runs bidirectional DIS optical flow
    with a forward-backward consistency gate and warps BOTH images halfway toward their
    midpoint, decaying smoothly to zero across `corridor_px`.
    """
    n = len(comp_small_imgs)
    h, w = owner_small.shape
    if n < 2:
        return [np.zeros((h, w, 2), dtype=np.float32) for _ in range(n)]

    # 1. Discover all seam-adjacent pairs (including horizontal 0/W-1 wrap!)
    right = np.roll(owner_small, -1, axis=1)
    down = np.roll(owner_small, -1, axis=0)

    pair_pixels: dict[tuple[int, int], list[np.ndarray]] = {}

    def _collect_edges(o1: np.ndarray, o2: np.ndarray, valid_mask: np.ndarray | None = None) -> None:
        diff = (o1 >= 0) & (o2 >= 0) & (o1 != o2)
        if valid_mask is not None:
            diff &= valid_mask
        ys, xs = np.where(diff)
        if len(ys) == 0:
            return
        a = o1[ys, xs]
        b = o2[ys, xs]
        lo = np.minimum(a, b)
        hi = np.maximum(a, b)
        keys = lo.astype(np.int64) * n + hi.astype(np.int64)
        uniq = np.unique(keys)
        for k in uniq:
            i_idx = int(k // n)
            j_idx = int(k % n)
            sel = keys == k
            pts = np.stack([ys[sel], xs[sel]], axis=1)
            pair_pixels.setdefault((i_idx, j_idx), []).append(pts)

    _collect_edges(owner_small, right)
    row_ok = np.ones((h, w), dtype=bool)
    row_ok[-1, :] = False
    _collect_edges(owner_small, down, row_ok)

    if not pair_pixels:
        return [np.zeros((h, w, 2), dtype=np.float32) for _ in range(n)]

    raw_grays = [cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) for img in comp_small_imgs]
    grays = [_enhance_gray(img) for img in comp_small_imgs]
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    dis.setFinestScale(1)
    dis.setPatchSize(8)
    dis.setPatchStride(4)

    flow_sum = [np.zeros((h, w, 2), dtype=np.float32) for _ in range(n)]
    weight_sum = [np.zeros((h, w), dtype=np.float32) for _ in range(n)]

    pad_wrap = min(w // 2, corridor_px + 12)

    for (i, j), chunks in pair_pixels.items():
        pts = np.concatenate(chunks, axis=0)
        if len(pts) < 10:
            continue

        seam_mask = np.zeros((h, w), dtype=np.uint8)
        seam_mask[pts[:, 0], pts[:, 1]] = 255

        # Distance from seam with circular horizontal wrap
        inv_seam = np.where(seam_mask > 0, np.uint8(0), np.uint8(255))
        inv_pad = np.pad(inv_seam, ((0, 0), (pad_wrap, pad_wrap)), mode="wrap")
        dist = cv2.distanceTransform(inv_pad, cv2.DIST_L2, 3)[:, pad_wrap:-pad_wrap]

        both_valid = (valid_small_masks[i] > 128) & (valid_small_masks[j] > 128)
        corridor = (dist <= float(corridor_px)) & both_valid
        if int(np.count_nonzero(corridor)) < 48:
            continue

        # Shift horizontally so corridor centroid sits at w // 2 (handles 0/360 seams seamlessly!)
        cx_c = _circular_centroid_x(corridor)
        shift = (w // 2) - cx_c

        corr_r = np.roll(corridor, shift, axis=1)
        dist_r = np.roll(dist, shift, axis=1)
        both_r = np.roll(both_valid, shift, axis=1)
        gi_r = np.roll(grays[i], shift, axis=1)
        gj_r = np.roll(grays[j], shift, axis=1)
        ri_r = np.roll(raw_grays[i], shift, axis=1)
        rj_r = np.roll(raw_grays[j], shift, axis=1)

        bx, by, bw, bh = cv2.boundingRect(corr_r.astype(np.uint8))
        pad_roi = 24
        x0 = max(0, bx - pad_roi)
        y0 = max(0, by - pad_roi)
        x1 = min(w, bx + bw + pad_roi)
        y1 = min(h, by + bh + pad_roi)
        if (x1 - x0) < 16 or (y1 - y0) < 16:
            continue

        roi_i = np.ascontiguousarray(gi_r[y0:y1, x0:x1])
        roi_j = np.ascontiguousarray(gj_r[y0:y1, x0:x1])
        raw_roi_i = ri_r[y0:y1, x0:x1]
        raw_roi_j = rj_r[y0:y1, x0:x1]
        roi_valid = both_r[y0:y1, x0:x1]
        roi_dist = dist_r[y0:y1, x0:x1]

        flow_ij = dis.calc(roi_i, roi_j, None).astype(np.float32)  # j(x + flow_ij) ~= i(x)
        flow_ji = dis.calc(roi_j, roi_i, None).astype(np.float32)  # i(x + flow_ji) ~= j(x)

        # Forward-backward consistency gating
        rh, rw = roi_i.shape
        grid_x, grid_y = np.meshgrid(
            np.arange(rw, dtype=np.float32),
            np.arange(rh, dtype=np.float32),
        )
        back_ji = cv2.remap(
            flow_ji,
            grid_x + flow_ij[..., 0],
            grid_y + flow_ij[..., 1],
            interpolation=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        )
        back_ij = cv2.remap(
            flow_ij,
            grid_x + flow_ji[..., 0],
            grid_y + flow_ji[..., 1],
            interpolation=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        )

        fb_err_ij = np.linalg.norm(flow_ij + back_ji, axis=-1)
        fb_err_ji = np.linalg.norm(flow_ji + back_ij, axis=-1)
        mag_ij = np.linalg.norm(flow_ij, axis=-1)
        mag_ji = np.linalg.norm(flow_ji, axis=-1)

        # Suppress flow inside blown-out windows (>=244) or crushed dark shadows (<=12)
        # so straight architectural mullions don't get S-warped by textureless glass regions
        tex_ok = cv2.GaussianBlur(
            ((raw_roi_i > 12) & (raw_roi_i < 244) & (raw_roi_j > 12) & (raw_roi_j < 244)).astype(np.float32),
            (0, 0),
            sigmaX=3.0,
            sigmaY=3.0,
        )

        conf_ij = (
            np.exp(-((fb_err_ij / 2.5) ** 2))
            * (mag_ij <= max_flow_px).astype(np.float32)
            * roi_valid.astype(np.float32)
            * tex_ok
        )
        conf_ji = (
            np.exp(-((fb_err_ji / 2.5) ** 2))
            * (mag_ji <= max_flow_px).astype(np.float32)
            * roi_valid.astype(np.float32)
            * tex_ok
        )

        # Smooth confidence-weighted flow fields strongly so straight mullions stay straight
        flow_ij_clean = cv2.GaussianBlur(flow_ij * conf_ij[..., None], (0, 0), sigmaX=11.0, sigmaY=11.0)
        flow_ji_clean = cv2.GaussianBlur(flow_ji * conf_ji[..., None], (0, 0), sigmaX=11.0, sigmaY=11.0)

        # Clamp smooth flow conservatively
        max_half = max_flow_px * 0.85
        flow_ij_clean = np.clip(flow_ij_clean, -max_half, max_half)
        flow_ji_clean = np.clip(flow_ji_clean, -max_half, max_half)

        t = np.clip(roi_dist / float(corridor_px), 0.0, 1.0).astype(np.float32)
        decay = 1.0 - (3.0 * t * t - 2.0 * t * t * t)  # 1 on seam -> 0 at corridor boundary

        # Backward warp offset for halfway morphing: -0.5 * decay * flow
        warp_i_roi = -0.5 * decay[..., None] * flow_ij_clean
        warp_j_roi = -0.5 * decay[..., None] * flow_ji_clean

        full_i_r = np.zeros((h, w, 2), dtype=np.float32)
        full_j_r = np.zeros((h, w, 2), dtype=np.float32)
        w_r = np.zeros((h, w), dtype=np.float32)

        full_i_r[y0:y1, x0:x1] = warp_i_roi
        full_j_r[y0:y1, x0:x1] = warp_j_roi
        w_r[y0:y1, x0:x1] = decay * roi_valid.astype(np.float32)

        w_unrolled = np.roll(w_r, -shift, axis=1)
        flow_sum[i] += np.roll(full_i_r, -shift, axis=1) * w_unrolled[..., None]
        flow_sum[j] += np.roll(full_j_r, -shift, axis=1) * w_unrolled[..., None]
        weight_sum[i] += w_unrolled
        weight_sum[j] += w_unrolled

    out_warps: list[np.ndarray] = []
    for idx in range(n):
        ws = weight_sum[idx]
        ok = ws > 1e-5
        w_field = np.zeros((h, w, 2), dtype=np.float32)
        w_field[ok] = flow_sum[idx][ok] / ws[ok, None]
        out_warps.append(w_field)

    return out_warps
