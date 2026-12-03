"""Cross-panorama 360° heading synchronization and North-normalization for multi-spot tours."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np

from sphere360.models import TourInfo
from sphere360.stitcher.xmp import inject_gpano_xmp
from sphere360.storage import SessionStore


@dataclass
class _PanoFeatures:
    descriptors: np.ndarray  # float32 (N, 128) RootSIFT
    az_deg: np.ndarray       # float32 (N,) azimuth in [-180, 180)
    el_deg: np.ndarray       # float32 (N,) elevation in [-90, 90]


def _circular_diff_deg(a: float, b: float) -> float:
    return ((float(a) - float(b) + 180.0) % 360.0) - 180.0


def _render_tangent_features(
    equirect_bgr: np.ndarray,
    n_views: int = 8,
    view_w: int = 512,
    view_h: int = 384,
    fov_h_deg: float = 80.0,
    pitch_deg: float = 0.0,
) -> _PanoFeatures:
    """Warp equirectangular image into rectilinear tangent views and extract spherical RootSIFT."""
    eh, ew = equirect_bgr.shape[:2]
    if ew > 2048:
        scale = 2048.0 / float(ew)
        equirect_bgr = cv2.resize(
            equirect_bgr,
            (2048, max(512, int(round(eh * scale)))),
            interpolation=cv2.INTER_AREA,
        )
        eh, ew = equirect_bgr.shape[:2]

    f = 0.5 * view_w / math.tan(math.radians(fov_h_deg * 0.5))
    cx = 0.5 * (view_w - 1.0)
    cy = 0.5 * (view_h - 1.0)

    us = (np.arange(view_w, dtype=np.float32) - cx) / f
    vs = (np.arange(view_h, dtype=np.float32) - cy) / f
    xu, yu = np.meshgrid(us, vs)
    rays_cam = np.stack([xu, yu, np.ones_like(xu)], axis=-1)
    rays_cam /= np.maximum(np.linalg.norm(rays_cam, axis=-1, keepdims=True), 1e-8)

    cp = math.cos(math.radians(pitch_deg))
    sp = math.sin(math.radians(pitch_deg))
    Rx = np.array([[1.0, 0.0, 0.0], [0.0, cp, sp], [0.0, -sp, cp]], dtype=np.float32)

    sift = cv2.SIFT_create(nfeatures=650)
    desc_chunks: list[np.ndarray] = []
    az_chunks: list[np.ndarray] = []
    el_chunks: list[np.ndarray] = []

    for v_idx in range(n_views):
        yaw_deg = v_idx * (360.0 / float(n_views))
        cy_v = math.cos(math.radians(yaw_deg))
        sy_v = math.sin(math.radians(yaw_deg))
        Ry = np.array([[cy_v, 0.0, sy_v], [0.0, 1.0, 0.0], [-sy_v, 0.0, cy_v]], dtype=np.float32)
        R_cam_to_pano = Ry @ Rx

        world_rays = rays_cam @ R_cam_to_pano.T
        lon = np.arctan2(world_rays[..., 0], world_rays[..., 2])
        lat = np.arcsin(np.clip(-world_rays[..., 1], -1.0, 1.0))

        map_x = ((lon / (2.0 * np.pi) + 0.5) * float(ew) - 0.5) % float(ew)
        map_y = np.clip((0.5 - lat / np.pi) * float(eh) - 0.5, 0.0, float(eh - 1))

        crop = cv2.remap(
            equirect_bgr,
            map_x.astype(np.float32),
            map_y.astype(np.float32),
            interpolation=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_WRAP,
        )
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        kps, desc = sift.detectAndCompute(gray, None)
        if desc is None or len(kps) == 0:
            continue

        # RootSIFT normalization improves repeatability under large viewpoint baselines
        desc_f = desc.astype(np.float32)
        desc_f /= np.maximum(np.sum(desc_f, axis=1, keepdims=True), 1e-8)
        desc_f = np.sqrt(desc_f)
        desc_f /= np.maximum(np.linalg.norm(desc_f, axis=1, keepdims=True), 1e-8)

        pts = np.array([kp.pt for kp in kps], dtype=np.float32)
        kx = (pts[:, 0] - cx) / f
        ky = (pts[:, 1] - cy) / f
        kr = np.stack([kx, ky, np.ones_like(kx)], axis=-1)
        kr /= np.maximum(np.linalg.norm(kr, axis=-1, keepdims=True), 1e-8)
        kw = kr @ R_cam_to_pano.T

        az = np.degrees(np.arctan2(kw[:, 0], kw[:, 2])).astype(np.float32)
        el = np.degrees(np.arcsin(np.clip(-kw[:, 1], -1.0, 1.0))).astype(np.float32)

        desc_chunks.append(desc_f)
        az_chunks.append(az)
        el_chunks.append(el)

    if not desc_chunks:
        return _PanoFeatures(
            descriptors=np.zeros((0, 128), dtype=np.float32),
            az_deg=np.zeros((0,), dtype=np.float32),
            el_deg=np.zeros((0,), dtype=np.float32),
        )

    return _PanoFeatures(
        descriptors=np.concatenate(desc_chunks, axis=0),
        az_deg=np.concatenate(az_chunks, axis=0),
        el_deg=np.concatenate(el_chunks, axis=0),
    )


def _estimate_ceiling_manhattan_angle(equirect_bgr: np.ndarray) -> tuple[float | None, float]:
    """Estimate dominant architectural grid axis mod 90° from ceiling bird's-eye IPM."""
    eh, ew = equirect_bgr.shape[:2]
    gray = cv2.cvtColor(equirect_bgr, cv2.COLOR_BGR2GRAY)
    size = 512
    # Ceiling plane normalized coords: radius 0.40..2.47 covers elevation ~22°..68°
    coords = np.linspace(-2.2, 2.2, size, dtype=np.float32)
    gx, gz = np.meshgrid(coords, coords[::-1])  # +X East, +Z North
    gy = -np.ones_like(gx)
    norm = np.sqrt(gx * gx + gy * gy + gz * gz)
    rx = gx / norm
    ry = gy / norm
    rz = gz / norm

    lat = np.arcsin(np.clip(-ry, -1.0, 1.0))
    lon = np.arctan2(rx, rz)
    el_deg = np.degrees(lat)

    map_x = ((lon / (2.0 * np.pi) + 0.5) * float(ew) - 0.5) % float(ew)
    map_y = np.clip((0.5 - lat / np.pi) * float(eh) - 0.5, 0.0, float(eh - 1))

    ipm = cv2.remap(gray, map_x, map_y, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
    dx = cv2.Sobel(ipm, cv2.CV_32F, 1, 0, ksize=3)
    dy = cv2.Sobel(ipm, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.hypot(dx, dy)
    ang = np.degrees(np.arctan2(dy, dx)) % 90.0

    # Mask valid ceiling band & ignore blurred polar cap near zenith (> 66°)
    mask = (el_deg >= 22.0) & (el_deg <= 66.0) & (mag > 8.0)
    if int(np.count_nonzero(mask)) < 400:
        return None, 0.0

    ang_m = ang[mask]
    mag_m = mag[mask]
    # 4-theta circular moment cleanly finds peak modulo 90° without histogram bin quantization bias
    theta4 = np.radians(4.0 * ang_m)
    c4 = float(np.sum(mag_m * np.cos(theta4)))
    s4 = float(np.sum(mag_m * np.sin(theta4)))
    total_w = float(np.sum(mag_m))
    if total_w <= 1e-6:
        return None, 0.0

    strength = math.hypot(c4, s4) / total_w
    alpha = (math.degrees(math.atan2(s4, c4)) / 4.0) % 90.0
    return float(alpha), float(strength)


def _estimate_pairwise_yaw(
    fi: _PanoFeatures,
    fj: _PanoFeatures,
    inlier_tol_deg: float = 9.0,
) -> tuple[float | None, int, float]:
    """Estimate relative heading delta_ij such that heading_j ~= heading_i + delta_ij (mod 360°)."""
    if len(fi.descriptors) < 20 or len(fj.descriptors) < 20:
        return None, 0, 999.0

    bf = cv2.BFMatcher(cv2.NORM_L2)
    knn_ij = bf.knnMatch(fi.descriptors, fj.descriptors, k=2)
    knn_ji = bf.knnMatch(fj.descriptors, fi.descriptors, k=2)

    good_ij: dict[int, int] = {}
    for pair in knn_ij:
        if len(pair) < 2:
            continue
        m1, m2 = pair
        if m1.distance < 0.78 * m2.distance:
            good_ij[m1.queryIdx] = m1.trainIdx

    good_ji: dict[int, int] = {}
    for pair in knn_ji:
        if len(pair) < 2:
            continue
        m1, m2 = pair
        if m1.distance < 0.78 * m2.distance:
            good_ji[m1.queryIdx] = m1.trainIdx

    deltas: list[float] = []
    for qi, tj in good_ij.items():
        if good_ji.get(tj) != qi:
            continue
        el_i = float(fi.el_deg[qi])
        el_j = float(fj.el_deg[tj])
        # Keep upper walls / ceiling / windows where translational baseline parallax stays bounded
        if el_i < -22.0 or el_j < -22.0:
            continue
        if abs(el_i - el_j) > 18.0:
            continue
        # Landmark at world bearing B: az_i = B - H_i, az_j = B - H_j => H_j - H_i = az_i - az_j
        d = (float(fi.az_deg[qi]) - float(fj.az_deg[tj])) % 360.0
        deltas.append(d)

    if len(deltas) < 10:
        return None, 0, 999.0

    cand = np.asarray(deltas, dtype=np.float64)
    # Exhaustive 1D circular RANSAC over candidate matches
    diff_mat = np.abs(((cand[:, None] - cand[None, :] + 180.0) % 360.0) - 180.0)
    inlier_mat = diff_mat <= inlier_tol_deg
    counts = np.sum(inlier_mat, axis=1)
    best_idx = int(np.argmax(counts))
    inliers = cand[inlier_mat[best_idx]]
    n_inl = len(inliers)
    if n_inl < 10:
        return None, n_inl, 999.0

    # Refine circular mean + tight second pass
    rad = np.radians(inliers)
    mean1 = math.degrees(math.atan2(float(np.mean(np.sin(rad))), float(np.mean(np.cos(rad))))) % 360.0
    res1 = np.abs(((cand - mean1 + 180.0) % 360.0) - 180.0)
    inliers2 = cand[res1 <= inlier_tol_deg]
    if len(inliers2) < 10:
        return None, len(inliers2), 999.0

    rad2 = np.radians(inliers2)
    mean2 = math.degrees(math.atan2(float(np.mean(np.sin(rad2))), float(np.mean(np.cos(rad2))))) % 360.0
    errs = ((inliers2 - mean2 + 180.0) % 360.0) - 180.0
    ang_std = float(np.std(errs))
    return float(mean2), int(len(inliers2)), float(ang_std)


def _bfs_hop_pairs(tour: TourInfo, max_hops: int = 2) -> list[tuple[str, str]]:
    adj: dict[str, list[str]] = {s.id: [lnk.to_spot_id for lnk in s.links] for s in tour.spots}
    pairs: set[tuple[str, str]] = set()
    for start in adj:
        visited = {start: 0}
        queue = [start]
        while queue:
            cur = queue.pop(0)
            d = visited[cur]
            if d >= max_hops:
                continue
            for nb in adj.get(cur, []):
                if nb not in visited:
                    visited[nb] = d + 1
                    queue.append(nb)
        for target, dist in visited.items():
            if 1 <= dist <= max_hops and start < target:
                pairs.add((start, target))
    return sorted(pairs)


def align_tour_headings(
    tour: TourInfo,
    session_store: SessionStore,
    anchor_spot_id: str | None = None,
    anchor_north_offset_deg: float | None = None,
    snap_manhattan: bool = True,
) -> dict[str, Any]:
    """Jointly synchronize `north_offset_deg` across all stitched panoramas in a Tour."""
    spots_by_id = {s.id: s for s in sorted(tour.spots, key=lambda x: x.order)}
    feats_by_id: dict[str, _PanoFeatures] = {}
    manhattan_by_id: dict[str, tuple[float | None, float]] = {}

    for sid, spot in spots_by_id.items():
        if not spot.session_id:
            continue
        try:
            sdir = session_store.session_dir(spot.session_id)
        except ValueError:
            continue
        prev = sdir / "outputs" / "preview.jpg"
        pano = sdir / "outputs" / "panorama.jpg"
        img_path = prev if prev.exists() else pano
        if not img_path.exists():
            continue
        img = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
        if img is None:
            continue
        feats_by_id[sid] = _render_tangent_features(img)
        manhattan_by_id[sid] = _estimate_ceiling_manhattan_angle(img)

    stitched_ids = list(feats_by_id.keys())
    if not stitched_ids:
        return {
            "anchor_spot_id": anchor_spot_id,
            "anchor_north_offset_deg": 0.0,
            "aligned_headings": {},
            "pair_results": [],
            "unaligned_spot_ids": [s.id for s in tour.spots],
        }

    if not anchor_spot_id or anchor_spot_id not in feats_by_id:
        anchor_spot_id = "central_hall_1" if "central_hall_1" in feats_by_id else stitched_ids[0]

    anchor_h = (
        float(anchor_north_offset_deg) % 360.0
        if anchor_north_offset_deg is not None
        else float(spots_by_id[anchor_spot_id].north_offset_deg) % 360.0
    )

    cand_pairs = [
        (a, b) for (a, b) in _bfs_hop_pairs(tour, max_hops=1) if a in feats_by_id and b in feats_by_id
    ]
    tested_pairs: set[tuple[str, str]] = set()
    pair_results: list[dict[str, Any]] = []
    edges: dict[str, list[tuple[str, float, float]]] = {sid: [] for sid in stitched_ids}

    def _eval_pair(i_id: str, j_id: str) -> None:
        key = (i_id, j_id) if i_id < j_id else (j_id, i_id)
        if key in tested_pairs:
            return
        tested_pairs.add(key)
        delta_ij, n_inl, ang_std = _estimate_pairwise_yaw(feats_by_id[i_id], feats_by_id[j_id])
        if delta_ij is not None and n_inl >= 10:
            w = float(n_inl) / (1.0 + 0.15 * ang_std)
            edges[i_id].append((j_id, delta_ij, w))
            edges[j_id].append((i_id, (-delta_ij) % 360.0, w))
            pair_results.append(
                {
                    "from_spot_id": i_id,
                    "to_spot_id": j_id,
                    "delta_deg": round(delta_ij, 2),
                    "inliers": n_inl,
                    "std_deg": round(ang_std, 2),
                }
            )

    for a, b in cand_pairs:
        _eval_pair(a, b)

    # First-pass spanning tree from anchor
    def _span_from_anchor() -> dict[str, float]:
        solved_map = {anchor_spot_id: anchor_h}
        while len(solved_map) < len(stitched_ids):
            best_edge: tuple[str, str, float, float] | None = None
            for u, hu in solved_map.items():
                for v, d_uv, w in edges[u]:
                    if v not in solved_map:
                        if best_edge is None or w > best_edge[3]:
                            best_edge = (u, v, d_uv, w)
            if best_edge is None:
                break
            u, v, d_uv, _ = best_edge
            solved_map[v] = (solved_map[u] + d_uv) % 360.0
        return solved_map

    solved = _span_from_anchor()

    # If any stitched nodes were still disconnected (e.g. partial capture / long corridor), try all remaining pairs
    if len(solved) < len(stitched_ids):
        missing = [sid for sid in stitched_ids if sid not in solved]
        for m_id in missing:
            for s_id in stitched_ids:
                if s_id != m_id:
                    _eval_pair(s_id, m_id)
        solved = _span_from_anchor()

    # Global weighted circular angular synchronization across all connected nodes (30 sweeps)
    sync_nodes = [sid for sid in solved if sid != anchor_spot_id]
    for _ in range(30):
        for v in sync_nodes:
            z_re = 0.0
            z_im = 0.0
            for u, d_vu, w in edges[v]:
                if u not in solved:
                    continue
                # solved[v] ~= solved[u] - d_vu; reject secondary 90/180-deg alias edges
                cand_deg_val = (solved[u] - d_vu) % 360.0
                if abs(_circular_diff_deg(cand_deg_val, solved[v])) > 25.0:
                    continue
                cand_rad = math.radians(cand_deg_val)
                z_re += w * math.cos(cand_rad)
                z_im += w * math.sin(cand_rad)
            if abs(z_re) + abs(z_im) > 1e-8:
                solved[v] = math.degrees(math.atan2(z_im, z_re)) % 360.0

    # Gentle ceiling Manhattan snap (clamped within +/-7 deg so it never flips 90 deg!)
    if snap_manhattan:
        anc_alpha, anc_strength = manhattan_by_id.get(anchor_spot_id, (None, 0.0))
        if anc_alpha is not None and anc_strength >= 0.08:
            # Rotating camera clockwise by +H rotates ceiling plane CCW by -H => (alpha + H) mod 90 is constant
            world_grid_mod90 = (anc_alpha + solved[anchor_spot_id]) % 90.0
            for sid in sync_nodes:
                alpha_k, str_k = manhattan_by_id.get(sid, (None, 0.0))
                if alpha_k is None or str_k < 0.08:
                    continue
                # Predicted heading modulo 90° to match world ceiling grid: H_k = world_grid - alpha_k (mod 90°)
                target_mod90 = (world_grid_mod90 - alpha_k) % 90.0
                # Nearest multiple of 90° to solved[sid]
                k90 = round((solved[sid] - target_mod90) / 90.0)
                snapped = (target_mod90 + 90.0 * k90) % 360.0
                err = _circular_diff_deg(snapped, solved[sid])
                if abs(err) <= 7.0:
                    solved[sid] = snapped % 360.0

    aligned_rounded = {sid: round(float(deg) % 360.0, 2) for sid, deg in solved.items()}
    unaligned = [s.id for s in tour.spots if s.id not in aligned_rounded]

    return {
        "anchor_spot_id": anchor_spot_id,
        "anchor_north_offset_deg": round(anchor_h, 2),
        "aligned_headings": aligned_rounded,
        "pair_results": pair_results,
        "unaligned_spot_ids": unaligned,
    }


def roll_equirectangular_to_north(jpeg_bytes: bytes, north_offset_deg: float) -> bytes:
    """Circularly roll equirectangular JPEG bytes horizontally so Building North (0°) sits at u=0.5."""
    offset = float(north_offset_deg) % 360.0
    if offset < 1e-4 or offset > 359.9999:
        return jpeg_bytes

    arr = np.frombuffer(jpeg_bytes, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        return jpeg_bytes
    h, w = img.shape[:2]
    shift_px = int(round((offset / 360.0) * float(w))) % w
    if shift_px == 0:
        return jpeg_bytes

    rolled = np.roll(img, shift_px, axis=1)
    ok, buf = cv2.imencode(".jpg", rolled, [int(cv2.IMWRITE_JPEG_QUALITY), 96])
    if not ok:
        return jpeg_bytes
    return inject_gpano_xmp(buf.tobytes(), width=w, height=h)
