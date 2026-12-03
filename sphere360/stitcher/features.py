"""Multi-scale SIFT feature extraction and gyro-guided geometric pair matching."""

from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np

from sphere360.stitcher.geometry import (
    pixels_to_unit_rays,
    rotation_angle_deg,
    rotation_from_ypr,
)


@dataclass
class ImageFeatures:
    index: int
    width: int
    height: int
    scale: float
    kpts_xy: np.ndarray  # (K, 2) in full-res pixel coords
    descriptors: np.ndarray  # (K, 128) float32


@dataclass
class PairMatch:
    i: int
    j: int
    pts_i: np.ndarray  # (M, 2) full-res pixel coords
    pts_j: np.ndarray  # (M, 2) full-res pixel coords
    num_inliers: int
    score: float


def extract_features(img_bgr: np.ndarray, index: int, max_dim: int = 1024) -> ImageFeatures:
    """Extract SIFT keypoints & descriptors at working resolution, mapped back to full-res coords."""
    h, w = img_bgr.shape[:2]
    scale = min(1.0, float(max_dim) / float(max(w, h)))
    if scale < 1.0:
        work = cv2.resize(
            img_bgr,
            (max(1, int(round(w * scale))), max(1, int(round(h * scale)))),
            interpolation=cv2.INTER_AREA,
        )
    else:
        work = img_bgr
    gray = cv2.cvtColor(work, cv2.COLOR_BGR2GRAY)

    sift = cv2.SIFT_create(nfeatures=5000, contrastThreshold=0.02, edgeThreshold=14)
    kps, desc = sift.detectAndCompute(gray, None)

    # Low-texture boost (dim rooms / smooth walls / ceilings)
    if desc is None or len(kps) < 400:
        clahe = cv2.createCLAHE(clipLimit=2.8, tileGridSize=(8, 8))
        enhanced = clahe.apply(gray)
        sift_sensitive = cv2.SIFT_create(nfeatures=5500, contrastThreshold=0.012, edgeThreshold=16)
        kps2, desc2 = sift_sensitive.detectAndCompute(enhanced, None)
        if desc2 is not None and (desc is None or len(kps2) > len(kps)):
            kps, desc = kps2, desc2

    if desc is None or len(kps) == 0:
        return ImageFeatures(
            index=index,
            width=w,
            height=h,
            scale=scale,
            kpts_xy=np.zeros((0, 2), dtype=np.float64),
            descriptors=np.zeros((0, 128), dtype=np.float32),
        )

    pts = np.array([kp.pt for kp in kps], dtype=np.float64) / scale
    return ImageFeatures(
        index=index,
        width=w,
        height=h,
        scale=scale,
        kpts_xy=pts,
        descriptors=np.asarray(desc, dtype=np.float32),
    )


def select_candidate_pairs(
    gyro_rotations: list[np.ndarray | None],
    fov_est_deg: float = 70.0,
) -> list[tuple[int, int]]:
    """Select overlapping image pairs via gyro angular distance + ring wraparound fallback."""
    n = len(gyro_rotations)
    if n < 2:
        return []

    has_all_gyro = all(r is not None for r in gyro_rotations)
    if not has_all_gyro:
        return [(i, j) for i in range(n) for j in range(i + 1, n)]

    pairs: set[tuple[int, int]] = set()
    max_sep = max(65.0, min(145.0, fov_est_deg * 1.45))

    for i in range(n):
        Ri = gyro_rotations[i]
        assert Ri is not None
        for j in range(i + 1, n):
            Rj = gyro_rotations[j]
            assert Rj is not None
            if rotation_angle_deg(Ri, Rj) <= max_sep:
                pairs.add((i, j))

    # Always guarantee consecutive ring neighbors and wraparound closure (0, N-1)
    for i in range(n):
        a, b = i, (i + 1) % n
        if a != b:
            pairs.add((min(a, b), max(a, b)))

    return sorted(pairs)


def _kabsch_rotation(rays_i: np.ndarray, rays_j: np.ndarray) -> np.ndarray:
    """Find R_ij minimizing || R_ij @ r_j - r_i ||_F (maps camera j -> camera i)."""
    H = rays_j.T @ rays_i
    U, _, Vt = np.linalg.svd(H)
    R = Vt.T @ U.T
    if np.linalg.det(R) < 0:
        Vt[-1, :] *= -1.0
        R = Vt.T @ U.T
    return R


def _subsample_spatial_grid(
    pts_i: np.ndarray,
    pts_j: np.ndarray,
    w_i: int,
    h_i: int,
    max_keep: int = 160,
    grid: int = 8,
) -> tuple[np.ndarray, np.ndarray]:
    """Keep spatially well-distributed matches across the overlap rather than clustering."""
    m = len(pts_i)
    if m <= max_keep:
        return pts_i, pts_j

    buckets: dict[tuple[int, int], list[int]] = {}
    for idx in range(m):
        gx = min(grid - 1, max(0, int(pts_i[idx, 0] / max(1, w_i) * grid)))
        gy = min(grid - 1, max(0, int(pts_i[idx, 1] / max(1, h_i) * grid)))
        buckets.setdefault((gx, gy), []).append(idx)

    selected: list[int] = []
    round_idx = 0
    keys = sorted(buckets.keys())
    while len(selected) < max_keep:
        added = False
        for k in keys:
            arr = buckets[k]
            if round_idx < len(arr):
                selected.append(arr[round_idx])
                added = True
                if len(selected) >= max_keep:
                    break
        if not added:
            break
        round_idx += 1

    sel = np.array(selected, dtype=np.int64)
    return pts_i[sel], pts_j[sel]


def _filter_inliers_3d_rotation(
    rays_i: np.ndarray,
    rays_j: np.ndarray,
    ang_thresh_deg: float = 1.8,
    iters: int = 100,
) -> tuple[np.ndarray, np.ndarray]:
    """2-point Kabsch RANSAC enforcing pure 3D spherical rotation consistency."""
    m = len(rays_i)
    if m < 2:
        return np.eye(3, dtype=np.float64), np.zeros(m, dtype=bool)
    rng = np.random.default_rng(0)
    cos_th = math.cos(math.radians(ang_thresh_deg))
    best_R = _kabsch_rotation(rays_i, rays_j)
    best_inl = np.sum(rays_i * (rays_j @ best_R.T), axis=1) >= cos_th
    best_cnt = int(np.count_nonzero(best_inl))

    for _ in range(iters):
        idx = rng.choice(m, size=2, replace=False)
        R = _kabsch_rotation(rays_i[idx], rays_j[idx])
        inl = np.sum(rays_i * (rays_j @ R.T), axis=1) >= cos_th
        cnt = int(np.count_nonzero(inl))
        if cnt > best_cnt:
            best_cnt = cnt
            best_inl = inl
            best_R = R

    if best_cnt >= 3:
        best_R = _kabsch_rotation(rays_i[best_inl], rays_j[best_inl])
        best_inl = np.sum(rays_i * (rays_j @ best_R.T), axis=1) >= cos_th
    return best_R, best_inl


def match_pair(
    feat_i: ImageFeatures,
    feat_j: ImageFeatures,
    f_est_i: float,
    f_est_j: float,
    gyro_rel_R_ij: np.ndarray | None = None,
    max_gyro_err_deg: float = 16.0,
    min_inliers: int | None = None,
) -> PairMatch | None:
    """Match SIFT features between two views with Lowe ratio + MAGSAC + 3D rotation RANSAC + gyro check."""
    req_inliers = min_inliers if min_inliers is not None else (12 if gyro_rel_R_ij is not None else 18)
    if len(feat_i.kpts_xy) < req_inliers or len(feat_j.kpts_xy) < req_inliers:
        return None

    matcher = cv2.BFMatcher(cv2.NORM_L2)
    knn_ij = matcher.knnMatch(feat_i.descriptors, feat_j.descriptors, k=2)

    good_i: list[int] = []
    good_j: list[int] = []
    for pair in knn_ij:
        if len(pair) < 2:
            continue
        m, n = pair
        if m.distance < 0.77 * n.distance:
            good_i.append(m.queryIdx)
            good_j.append(m.trainIdx)

    if len(good_i) < req_inliers:
        return None

    pts_i = feat_i.kpts_xy[good_i]
    pts_j = feat_j.kpts_xy[good_j]

    # Geometric verification via MAGSAC (fallback to RANSAC)
    thresh_px = 5.0 / max(0.25, min(feat_i.scale, feat_j.scale))
    method = getattr(cv2, "USAC_MAGSAC", cv2.RANSAC)
    H, mask = cv2.findHomography(pts_i, pts_j, method, ransacReprojThreshold=thresh_px, maxIters=3000)
    if H is None or mask is None:
        H, mask = cv2.findHomography(pts_i, pts_j, cv2.RANSAC, ransacReprojThreshold=thresh_px)
    if H is None or mask is None:
        return None

    inliers = mask.ravel().astype(bool)
    if int(np.count_nonzero(inliers)) < req_inliers:
        return None

    pts_i_h = pts_i[inliers]
    pts_j_h = pts_j[inliers]

    # Enforce rigid 3D spherical rotation consistency (tolerates uncalibrated radial k1 corner bend)
    rays_i = pixels_to_unit_rays(
        pts_i_h, 0.5 * (feat_i.width - 1.0), 0.5 * (feat_i.height - 1.0), f_est_i, 0.0
    )
    rays_j = pixels_to_unit_rays(
        pts_j_h, 0.5 * (feat_j.width - 1.0), 0.5 * (feat_j.height - 1.0), f_est_j, 0.0
    )
    R_vis, rot_inl = _filter_inliers_3d_rotation(rays_i, rays_j, ang_thresh_deg=3.8)
    num_inliers = int(np.count_nonzero(rot_inl))
    if num_inliers < req_inliers:
        return None

    pts_i_in = pts_i_h[rot_inl]
    pts_j_in = pts_j_h[rot_inl]

    if gyro_rel_R_ij is not None:
        if rotation_angle_deg(R_vis, gyro_rel_R_ij) > max_gyro_err_deg:
            return None

    sub_i, sub_j = _subsample_spatial_grid(
        pts_i_in, pts_j_in, feat_i.width, feat_i.height, max_keep=160
    )
    score = float(num_inliers) / max(1.0, math.sqrt(len(good_i)))
    return PairMatch(
        i=feat_i.index,
        j=feat_j.index,
        pts_i=sub_i,
        pts_j=sub_j,
        num_inliers=num_inliers,
        score=score,
    )


def gyro_rotations_from_shots(shots_meta: list[dict[str, object]]) -> list[np.ndarray | None]:
    """Convert shot metadata (yaw, pitch, roll) to camera-to-world matrices or None."""
    rots: list[np.ndarray | None] = []
    for m in shots_meta:
        if m.get("has_gyro") and m.get("yaw") is not None and m.get("pitch") is not None:
            rots.append(
                rotation_from_ypr(
                    float(m["yaw"]),  # type: ignore[arg-type]
                    float(m["pitch"]),  # type: ignore[arg-type]
                    float(m.get("roll") or 0.0),  # type: ignore[arg-type]
                )
            )
        else:
            rots.append(None)
    return rots
