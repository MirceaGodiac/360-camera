"""Global sparse spherical ray bundle adjustment with gravity lock and loop-closure focal calibration."""

from __future__ import annotations

import heapq
import math

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix

from sphere360.stitcher.features import ImageFeatures, PairMatch
from sphere360.stitcher.geometry import (
    matrix_to_rodrigues,
    pixels_to_unit_rays,
    rodrigues_to_matrix,
    rotation_angle_deg,
    rotation_from_ypr,
    ypr_from_rotation,
)


def _kabsch(rays_target: np.ndarray, rays_source: np.ndarray) -> np.ndarray:
    """Find R such that R @ rays_source[k] ~= rays_target[k]."""
    H = rays_source.T @ rays_target
    U, _, Vt = np.linalg.svd(H)
    R = Vt.T @ U.T
    if np.linalg.det(R) < 0:
        Vt[-1, :] *= -1.0
        R = Vt.T @ U.T
    return R


def _pair_kabsch_rel(
    pm: PairMatch,
    u: int,
    v: int,
    features: list[ImageFeatures],
    f_norm_init: float,
) -> np.ndarray:
    """Compute R_uv mapping camera v -> camera u from match correspondences."""
    fu = features[u]
    fv = features[v]
    f_u = f_norm_init * max(fu.width, fu.height)
    f_v = f_norm_init * max(fv.width, fv.height)
    pts_u = pm.pts_i if pm.i == u else pm.pts_j
    pts_v = pm.pts_j if pm.i == u else pm.pts_i
    rays_u = pixels_to_unit_rays(
        pts_u, 0.5 * (fu.width - 1.0), 0.5 * (fu.height - 1.0), f_u, 0.0
    )
    rays_v = pixels_to_unit_rays(
        pts_v, 0.5 * (fv.width - 1.0), 0.5 * (fv.height - 1.0), f_v, 0.0
    )
    return _kabsch(rays_u, rays_v)


def _build_mst_rotations(
    n: int,
    features: list[ImageFeatures],
    matches: list[PairMatch],
    gyro_rots: list[np.ndarray | None],
    f_norm_test: float,
) -> tuple[list[np.ndarray], int, set[int], list[int]]:
    """Build initial camera poses using Prim's Maximum Spanning Tree."""
    adj: dict[int, list[tuple[int, PairMatch]]] = {i: [] for i in range(n)}
    for m in matches:
        adj[m.i].append((m.j, m))
        adj[m.j].append((m.i, m))

    anchor = max(
        range(n),
        key=lambda i: (sum(pm.num_inliers * pm.score for _, pm in adj[i]), -i),
    )

    R_init: list[np.ndarray | None] = [None] * n
    if gyro_rots[anchor] is not None:
        R_init[anchor] = gyro_rots[anchor].copy()  # type: ignore[union-attr]
    else:
        R_init[anchor] = np.eye(3, dtype=np.float64)

    visited = {anchor}
    heap: list[tuple[float, int, int, PairMatch]] = []
    for v, pm in adj[anchor]:
        weight = pm.num_inliers * max(1.0, pm.score)
        heapq.heappush(heap, (-weight, anchor, v, pm))

    while heap:
        _, u, v, pm = heapq.heappop(heap)
        if v in visited:
            continue
        R_uv = _pair_kabsch_rel(pm, u, v, features, f_norm_test)
        R_init[v] = R_init[u] @ R_uv  # type: ignore[operator]
        visited.add(v)
        for nxt, npm in adj[v]:
            if nxt not in visited:
                w = npm.num_inliers * max(1.0, npm.score)
                heapq.heappush(heap, (-w, v, nxt, npm))

    unmatched_nodes = [i for i in range(n) if R_init[i] is None]
    placed_with_gyro = [i for i in visited if gyro_rots[i] is not None]
    for i in unmatched_nodes:
        if gyro_rots[i] is not None and placed_with_gyro:
            ref = min(placed_with_gyro, key=lambda idx: abs(idx - i))
            R_rel = gyro_rots[ref].T @ gyro_rots[i]  # type: ignore[union-attr]
            R_init[i] = R_init[ref] @ R_rel  # type: ignore[operator]
        elif gyro_rots[i] is not None:
            R_init[i] = gyro_rots[i].copy()  # type: ignore[union-attr]
        else:
            R_init[i] = np.eye(3, dtype=np.float64)

    final_rots = [r if r is not None else np.eye(3, dtype=np.float64) for r in R_init]
    return final_rots, anchor, visited, unmatched_nodes


def _build_initial_rotations(
    n: int,
    features: list[ImageFeatures],
    matches: list[PairMatch],
    gyro_rots: list[np.ndarray | None],
    f_norm_init: float,
) -> tuple[list[np.ndarray], int, bool, list[int], list[PairMatch], float]:
    """Initialize closed-loop poses cleanly (direct gyro when full, MST + focal sweep when not)."""
    all_gyro = all(r is not None for r in gyro_rots)
    adj_count = [0] * n
    for m in matches:
        adj_count[m.i] += 1
        adj_count[m.j] += 1

    if all_gyro:
        final_rots = [r.copy() for r in gyro_rots]  # type: ignore[union-attr]
        anchor = max(range(n), key=lambda i: (adj_count[i], -i))
        visited = {i for i in range(n) if adj_count[i] > 0}
        unmatched_nodes = [i for i in range(n) if adj_count[i] == 0]
        # Gyro already rejected huge false matches in match_pair; keep all verified loop edges!
        consistent_matches = list(matches)
        f_norm_best = f_norm_init
    else:
        # Sweep focal scale candidates when gyro is absent/partial to get clean MST loop closure
        best_score = float("inf")
        best_tuple = None
        candidates = [1.0, 0.82, 1.22, 0.68, 1.42] if len(matches) >= n else [1.0]
        for mult in candidates:
            f_cand = f_norm_init * mult
            rots, anc, vis, unm = _build_mst_rotations(n, features, matches, gyro_rots, f_cand)
            errs = []
            for pm in matches:
                if pm.i in vis and pm.j in vis:
                    R_mst_rel = rots[pm.i].T @ rots[pm.j]
                    R_vis_rel = _pair_kabsch_rel(pm, pm.i, pm.j, features, f_cand)
                    ang = rotation_angle_deg(R_mst_rel, R_vis_rel)
                    if ang <= 55.0:
                        errs.append(ang)
            # Prefer high inlier edge count and low cycle discrepancy
            score = (sum(errs) / max(1, len(errs))) - 0.5 * len(errs)
            if score < best_score:
                best_score = score
                best_tuple = (rots, anc, vis, unm, f_cand)

        assert best_tuple is not None
        final_rots, anchor, visited, unmatched_nodes, f_norm_best = best_tuple

        # Prune ONLY gross opposite-wall false matches (> 65 deg discrepancy vs MST)
        consistent_matches = []
        for pm in matches:
            if pm.i in visited and pm.j in visited:
                R_mst_rel = final_rots[pm.i].T @ final_rots[pm.j]
                R_vis_rel = _pair_kabsch_rel(pm, pm.i, pm.j, features, f_norm_best)
                if rotation_angle_deg(R_mst_rel, R_vis_rel) <= 65.0:
                    consistent_matches.append(pm)
            else:
                consistent_matches.append(pm)

    # Detect 360° loop closure on consistent matches
    has_cycle = len(consistent_matches) >= max(3, len(visited))
    yaws = []
    for i in visited:
        yw, _, _ = ypr_from_rotation(final_rots[i])
        yaws.append(yw % 360.0)
    yaw_span = 0.0
    if len(yaws) >= 3:
        yaws_sorted = sorted(yaws)
        gaps = [yaws_sorted[k + 1] - yaws_sorted[k] for k in range(len(yaws_sorted) - 1)]
        gaps.append(360.0 - yaws_sorted[-1] + yaws_sorted[0])
        yaw_span = 360.0 - max(gaps)
    has_360_loop = has_cycle and yaw_span >= 240.0

    return final_rots, anchor, has_360_loop, unmatched_nodes, consistent_matches, f_norm_best


def _wave_correct_rotations(rotations: list[np.ndarray]) -> list[np.ndarray]:
    """Fallback horizon leveling when no accelerometer/gyro gravity reading exists."""
    try:
        rmats = [np.asarray(r, dtype=np.float32) for r in rotations]
        corrected = cv2.detail.waveCorrect(rmats, cv2.detail.WAVE_CORRECT_HORIZ)
        return [np.asarray(r, dtype=np.float64) for r in corrected]
    except Exception:
        return rotations


def solve_spherical_bundle(
    features: list[ImageFeatures],
    matches: list[PairMatch],
    gyro_rots: list[np.ndarray | None],
    f_norm_init: float,
    horizon_lock: bool = True,
) -> tuple[list[np.ndarray], float, float, float, dict[str, float | int | bool]]:
    """Run 2-stage sparse spherical ray bundle adjustment optimizing R_i, focal f, and (k1, k2).

    Returns (rotations_cam_to_world, f_norm_solved, k1_solved, k2_solved, metrics).
    """
    n = len(features)
    if n == 0:
        return [], f_norm_init, 0.0, 0.0, {}
    if n == 1 or len(matches) == 0:
        rots = [
            r.copy() if r is not None else np.eye(3, dtype=np.float64)
            for r in gyro_rots
        ]
        return rots, f_norm_init, 0.0, 0.0, {
            "aligned_shots": n if all(r is not None for r in gyro_rots) else 1,
            "rms_reproj_deg": 0.0,
            "rms_reproj_px": 0.0,
            "has_360_loop": False,
        }

    R_base, anchor, has_360_loop, unmatched_nodes, active_matches, f_norm_start = _build_initial_rotations(
        n, features, matches, gyro_rots, f_norm_init
    )
    if not active_matches:
        active_matches = matches

    # Precompute gravity vectors in camera frame (yaw-invariant!) when gyro pitch/roll exist
    cam_gravity: list[np.ndarray | None] = []
    has_any_gravity = False
    for i in range(n):
        gr = gyro_rots[i]
        if horizon_lock and gr is not None:
            _, p_deg, r_deg = ypr_from_rotation(gr)
            R_pr = rotation_from_ypr(0.0, p_deg, r_deg)
            g_cam = R_pr.T @ np.array([0.0, 1.0, 0.0], dtype=np.float64)
            cam_gravity.append(g_cam)
            has_any_gravity = True
        else:
            cam_gravity.append(None)

    # Collect soft gyro relative constraints
    gyro_edges: list[tuple[int, int, np.ndarray, float]] = []
    unmatched_set = set(unmatched_nodes)
    for i in range(n):
        j = (i + 1) % n
        if i == j:
            continue
        gi, gj = gyro_rots[i], gyro_rots[j]
        if gi is not None and gj is not None:
            w = 0.35 if (i in unmatched_set or j in unmatched_set) else 0.025
            gyro_edges.append((i, j, gi.T @ gj, w))

    matched_gyro = [i for i in range(n) if i not in unmatched_set and gyro_rots[i] is not None]
    for u in unmatched_nodes:
        if gyro_rots[u] is not None and matched_gyro:
            ref = min(matched_gyro, key=lambda idx: abs(idx - u))
            if abs(ref - u) > 1:
                gyro_edges.append((ref, u, gyro_rots[ref].T @ gyro_rots[u], 0.35))

    anchor_fwd_x0 = float((R_base[anchor] @ np.array([0.0, 0.0, 1.0]))[0])
    world_down = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    w_grav = 0.25 if has_any_gravity else 0.0
    w_focal_prior = 0.015 if has_360_loop else 0.35
    w_k1_prior = 0.05
    w_k2_prior = 0.08

    def _run_stage(
        stage_matches: list[PairMatch],
        optimize_distortion: bool,
        init_params: np.ndarray,
        max_nfev: int,
    ) -> np.ndarray:
        num_cam_vars = 3 * n
        num_vars = num_cam_vars + (3 if optimize_distortion else 1)
        f_col = num_cam_vars
        k1_col = num_cam_vars + 1
        k2_col = num_cam_vars + 2

        n_feat_res = sum(3 * len(m.pts_i) for m in stage_matches)
        n_grav_res = sum(3 for g in cam_gravity if g is not None)
        n_gyro_res = 3 * len(gyro_edges)
        n_gauge_res = 1 if has_any_gravity else 3
        n_prior_res = 3 if optimize_distortion else 1
        total_res = n_feat_res + n_grav_res + n_gyro_res + n_gauge_res + n_prior_res

        sparsity = lil_matrix((total_res, num_vars), dtype=int)
        row = 0
        for m in stage_matches:
            count = 3 * len(m.pts_i)
            ci0, cj0 = 3 * m.i, 3 * m.j
            sparsity[row : row + count, ci0 : ci0 + 3] = 1
            sparsity[row : row + count, cj0 : cj0 + 3] = 1
            sparsity[row : row + count, f_col] = 1
            if optimize_distortion:
                sparsity[row : row + count, k1_col] = 1
                sparsity[row : row + count, k2_col] = 1
            row += count
        for i, g in enumerate(cam_gravity):
            if g is not None:
                sparsity[row : row + 3, 3 * i : 3 * i + 3] = 1
                row += 3
        for i, j, _, _ in gyro_edges:
            sparsity[row : row + 3, 3 * i : 3 * i + 3] = 1
            sparsity[row : row + 3, 3 * j : 3 * j + 3] = 1
            row += 3
        sparsity[row : row + n_gauge_res, 3 * anchor : 3 * anchor + 3] = 1
        row += n_gauge_res
        sparsity[row, f_col] = 1
        row += 1
        if optimize_distortion:
            sparsity[row, k1_col] = 1
            sparsity[row + 1, k2_col] = 1
            row += 2

        def residuals(params: np.ndarray) -> np.ndarray:
            f_norm = f_norm_start * math.exp(float(params[f_col]))
            k1 = float(params[k1_col]) if optimize_distortion else 0.0
            k2 = float(params[k2_col]) if optimize_distortion else 0.0

            R_curr = [
                R_base[i] @ rodrigues_to_matrix(params[3 * i : 3 * i + 3])
                for i in range(n)
            ]

            chunks: list[np.ndarray] = []
            for m in stage_matches:
                fi = features[m.i]
                fj = features[m.j]
                ri = pixels_to_unit_rays(
                    m.pts_i,
                    0.5 * (fi.width - 1.0),
                    0.5 * (fi.height - 1.0),
                    f_norm * max(fi.width, fi.height),
                    k1,
                    k2,
                )
                rj = pixels_to_unit_rays(
                    m.pts_j,
                    0.5 * (fj.width - 1.0),
                    0.5 * (fj.height - 1.0),
                    f_norm * max(fj.width, fj.height),
                    k1,
                    k2,
                )
                diff = (ri @ R_curr[m.i].T) - (rj @ R_curr[m.j].T)
                chunks.append(diff.ravel())

            for i, g in enumerate(cam_gravity):
                if g is not None:
                    chunks.append(w_grav * ((R_curr[i] @ g) - world_down))

            for i, j, R_rel_gyro, w_g in gyro_edges:
                R_err = (R_curr[i].T @ R_curr[j]) @ R_rel_gyro.T
                chunks.append(w_g * matrix_to_rodrigues(R_err))

            if has_any_gravity:
                fwd_x = float((R_curr[anchor] @ np.array([0.0, 0.0, 1.0]))[0])
                chunks.append(np.array([0.8 * (fwd_x - anchor_fwd_x0)], dtype=np.float64))
            else:
                chunks.append(0.8 * params[3 * anchor : 3 * anchor + 3])

            chunks.append(np.array([w_focal_prior * float(params[f_col])], dtype=np.float64))
            if optimize_distortion:
                chunks.append(np.array([w_k1_prior * k1, w_k2_prior * k2], dtype=np.float64))

            return np.concatenate(chunks)

        lb = np.full(num_vars, -1.5, dtype=np.float64)
        ub = np.full(num_vars, 1.5, dtype=np.float64)
        lb[f_col] = math.log(0.45)
        ub[f_col] = math.log(2.0)
        if optimize_distortion:
            lb[k1_col] = -0.30
            ub[k1_col] = 0.20
            lb[k2_col] = -0.15
            ub[k2_col] = 0.15

        res = least_squares(
            residuals,
            init_params,
            bounds=(lb, ub),
            method="trf",
            loss="soft_l1",
            f_scale=0.005,
            jac_sparsity=sparsity,
            ftol=1e-7,
            xtol=1e-7,
            max_nfev=max_nfev,
        )
        return res.x

    # Stage 1: Rotations + Focal Length
    p0 = np.zeros(3 * n + 1, dtype=np.float64)
    p1 = _run_stage(active_matches, optimize_distortion=False, init_params=p0, max_nfev=65)

    # Prune ONLY gross outlier edges (> 5.0 deg median error) to preserve real parallax pairs
    f_s1 = f_norm_start * math.exp(float(p1[3 * n]))
    R_s1 = [R_base[i] @ rodrigues_to_matrix(p1[3 * i : 3 * i + 3]) for i in range(n)]
    clean_matches: list[PairMatch] = []
    for m in active_matches:
        fi, fj = features[m.i], features[m.j]
        ri = pixels_to_unit_rays(
            m.pts_i, 0.5 * (fi.width - 1.0), 0.5 * (fi.height - 1.0), f_s1 * max(fi.width, fi.height), 0.0
        )
        rj = pixels_to_unit_rays(
            m.pts_j, 0.5 * (fj.width - 1.0), 0.5 * (fj.height - 1.0), f_s1 * max(fj.width, fj.height), 0.0
        )
        ang = np.degrees(np.arccos(np.clip(np.sum((ri @ R_s1[m.i].T) * (rj @ R_s1[m.j].T), axis=1), -1.0, 1.0)))
        if float(np.median(ang)) <= 5.0:
            clean_matches.append(m)
    if len(clean_matches) >= max(2, len(active_matches) // 2):
        active_matches = clean_matches

    # Stage 2: Joint refinement of Rotations + Focal Length + (k1, k2)
    p1_k = np.concatenate([p1, np.array([0.0, 0.0], dtype=np.float64)])
    p2 = _run_stage(active_matches, optimize_distortion=True, init_params=p1_k, max_nfev=75)

    f_norm_solved = f_norm_start * math.exp(float(p2[3 * n]))
    k1_solved = float(p2[3 * n + 1])
    k2_solved = float(p2[3 * n + 2])
    R_solved = [
        R_base[i] @ rodrigues_to_matrix(p2[3 * i : 3 * i + 3]) for i in range(n)
    ]

    if not has_any_gravity:
        R_solved = _wave_correct_rotations(R_solved)

    # Evaluate exact angular & pixel RMS reprojection error over all clean matches
    sq_ang_rad: list[np.ndarray] = []
    mean_f_px = float(np.mean([f_norm_solved * max(ft.width, ft.height) for ft in features]))
    for m in active_matches:
        fi, fj = features[m.i], features[m.j]
        ri = pixels_to_unit_rays(
            m.pts_i,
            0.5 * (fi.width - 1.0),
            0.5 * (fi.height - 1.0),
            f_norm_solved * max(fi.width, fi.height),
            k1_solved,
            k2_solved,
        )
        rj = pixels_to_unit_rays(
            m.pts_j,
            0.5 * (fj.width - 1.0),
            0.5 * (fj.height - 1.0),
            f_norm_solved * max(fj.width, fj.height),
            k1_solved,
            k2_solved,
        )
        wi = ri @ R_solved[m.i].T
        wj = rj @ R_solved[m.j].T
        dots = np.clip(np.sum(wi * wj, axis=1), -1.0, 1.0)
        angles = np.arccos(dots)
        sq_ang_rad.append(angles * angles)

    if sq_ang_rad:
        all_sq = np.concatenate(sq_ang_rad)
        rms_rad = math.sqrt(float(np.mean(all_sq)))
    else:
        rms_rad = 0.0

    rms_deg = math.degrees(rms_rad)
    rms_px = rms_rad * mean_f_px

    has_any_gyro = any(r is not None for r in gyro_rots)
    metrics: dict[str, float | int | bool] = {
        "aligned_shots": n - len(unmatched_nodes) if not has_any_gyro else n,
        "unmatched_shots": len(unmatched_nodes),
        "rms_reproj_deg": round(rms_deg, 4),
        "rms_reproj_px": round(rms_px, 3),
        "has_360_loop": has_360_loop,
    }
    return R_solved, f_norm_solved, k1_solved, k2_solved, metrics
