"""End-to-end 360° stitching orchestrator connecting all pipeline stages."""

from __future__ import annotations

import datetime as dt
import math
import time
from pathlib import Path
from typing import Callable

import cv2
import numpy as np

from sphere360.config import QUALITY_PRESETS
from sphere360.models import ShotMeta, StitchConfig, StitchDiagnostics
from sphere360.stitcher.bundle import solve_spherical_bundle
from sphere360.stitcher.blender import (
    apply_unsharp_mask,
    blend_circular_multiband,
    fill_polar_caps,
    get_gpu_status,
)
from sphere360.stitcher.exposure import (
    apply_exposure_gain,
    apply_blocks_vignette_compensation,
    solve_cyclic_rgb_gains,
)
from sphere360.stitcher.features import (
    extract_features,
    gyro_rotations_from_shots,
    match_pair,
    select_candidate_pairs,
)
from sphere360.stitcher.geometry import estimate_initial_focal, warp_image_to_equirect
from sphere360.stitcher.hugin_backend import stitch_with_hugin, stitch_with_opencv_stitcher
from sphere360.stitcher.parallax import (
    compute_optical_flow_seam_warps,
    solve_elastic_spherical_meshes,
)
from sphere360.stitcher.seams import find_periodic_seams, render_seam_overlay
from sphere360.stitcher.xmp import inject_gpano_xmp

ProgressCallback = Callable[[str, int, str], None]


def _compute_seam_deltas(pano_bgr: np.ndarray) -> tuple[float, float]:
    """Measure horizontal 0°/360° wraparound pixel continuity vs interior adjacent columns."""
    h, w = pano_bgr.shape[:2]
    # Focus on middle 50% vertical band where real scene imagery lives
    y0, y1 = h // 4, (3 * h) // 4
    mid = pano_bgr[y0:y1].astype(np.float32)
    wrap_delta = float(np.mean(np.abs(mid[:, 0] - mid[:, -1])))
    # Compare with median column-to-column gradient in the interior
    interior_diffs = np.mean(np.abs(mid[:, 1:] - mid[:, :-1]), axis=(0, 2))
    interior_delta = float(np.median(interior_diffs))
    return round(wrap_delta, 3), round(interior_delta, 3)


def _save_jpeg_with_gpano(path: Path, bgr: np.ndarray, quality: int = 93, heading_deg: float = 0.0) -> None:
    h, w = bgr.shape[:2]
    ok, buf = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise RuntimeError(f"Failed to encode JPEG for {path}")
    xmp_bytes = inject_gpano_xmp(buf.tobytes(), width=w, height=h, heading_deg=heading_deg)
    path.write_bytes(xmp_bytes)


def run_stitch_pipeline(
    image_paths: list[Path],
    metas: list[ShotMeta],
    output_dir: Path,
    config: StitchConfig | None = None,
    progress_cb: ProgressCallback | None = None,
) -> StitchDiagnostics:
    """Stitch a sequence of photos (with optional gyro metadata) into a seamless 360° panorama."""
    if config is None:
        config = StitchConfig()
    if len(image_paths) < 2:
        raise ValueError("At least 2 photos are required to stitch a panorama.")
    if len(image_paths) != len(metas):
        raise ValueError("image_paths and metas must have equal length.")

    def emit(stage: str, pct: int, msg: str) -> None:
        if progress_cb is not None:
            progress_cb(stage, pct, msg)

    t_start = time.perf_counter()
    timings: dict[str, float] = {}
    warnings: list[str] = []

    preset = QUALITY_PRESETS.get(config.quality, QUALITY_PRESETS["high"])
    out_w = int(preset["width"])
    out_h = int(preset["height"])
    output_dir.mkdir(parents=True, exist_ok=True)

    emit("loading", 5, f"Loading {len(image_paths)} source frames...")
    t0 = time.perf_counter()
    images: list[np.ndarray] = []
    for p in image_paths:
        img = cv2.imread(str(p), cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError(f"Could not read image: {p}")
        images.append(img)
    timings["load"] = round(time.perf_counter() - t0, 3)

    n = len(images)
    meta_dicts = [m.model_dump() for m in metas]
    used_gyro = any(m.has_gyro and m.yaw is not None for m in metas)

    # Initial focal estimate
    f_ests: list[float] = []
    fov_ests: list[float] = []
    for img, m in zip(images, metas):
        ih, iw = img.shape[:2]
        f_px = estimate_initial_focal(iw, ih, fov_h_deg=m.fov_h_deg, focal_35mm=m.focal_35mm)
        f_ests.append(f_px)
        fov_ests.append(math.degrees(2.0 * math.atan(0.5 * iw / f_px)))
    f_norm_init = float(np.median([f / max(img.shape[1], img.shape[0]) for f, img in zip(f_ests, images)]))
    fov_est_median = float(np.median(fov_ests))

    # Optional external engines (Hugin / OpenCV Stitcher)
    if config.engine == "hugin":
        emit("hugin", 30, "Running Hugin + Enblend (--wrap=horizontal)...")
        t_eng = time.perf_counter()
        pano = stitch_with_hugin(image_paths, out_w, out_h, hfov_deg=fov_est_median)
        timings["hugin"] = round(time.perf_counter() - t_eng, 3)
        wrap_delta, int_delta = _compute_seam_deltas(pano)
        _save_jpeg_with_gpano(output_dir / "panorama.jpg", pano, quality=94)
        prev = cv2.resize(pano, (min(2048, out_w), min(1024, out_h)), interpolation=cv2.INTER_AREA)
        _save_jpeg_with_gpano(output_dir / "preview.jpg", prev, quality=88)
        diag = StitchDiagnostics(
            engine="hugin",
            quality=config.quality,
            output_width=out_w,
            output_height=out_h,
            num_shots=n,
            aligned_shots=n,
            matched_pairs=0,
            inlier_matches_total=0,
            rms_reproj_deg=0.0,
            rms_reproj_px=0.0,
            focal_px_full=round(f_ests[0], 2),
            fov_h_deg=round(fov_est_median, 2),
            k1=0.0,
            has_360_loop=True,
            wrap_seam_delta=wrap_delta,
            interior_seam_delta=int_delta,
            coverage_pct=100.0,
            stage_timings_s=timings,
            total_time_s=round(time.perf_counter() - t_start, 3),
            used_gyro=used_gyro,
            created_at=dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        )
        (output_dir / "diagnostics.json").write_text(diag.model_dump_json(indent=2), encoding="utf-8")
        emit("done", 100, "Hugin 360° stitch complete.")
        return diag

    if config.engine == "opencv-stitcher":
        emit("opencv", 35, "Running OpenCV Stitcher...")
        t_eng = time.perf_counter()
        pano = stitch_with_opencv_stitcher(images, out_w, out_h)
        timings["opencv_stitcher"] = round(time.perf_counter() - t_eng, 3)
        wrap_delta, int_delta = _compute_seam_deltas(pano)
        _save_jpeg_with_gpano(output_dir / "panorama.jpg", pano, quality=94)
        prev = cv2.resize(pano, (min(2048, out_w), min(1024, out_h)), interpolation=cv2.INTER_AREA)
        _save_jpeg_with_gpano(output_dir / "preview.jpg", prev, quality=88)
        diag = StitchDiagnostics(
            engine="opencv-stitcher",
            quality=config.quality,
            output_width=out_w,
            output_height=out_h,
            num_shots=n,
            aligned_shots=n,
            matched_pairs=0,
            inlier_matches_total=0,
            rms_reproj_deg=0.0,
            rms_reproj_px=0.0,
            focal_px_full=round(f_ests[0], 2),
            fov_h_deg=round(fov_est_median, 2),
            k1=0.0,
            has_360_loop=False,
            wrap_seam_delta=wrap_delta,
            interior_seam_delta=int_delta,
            coverage_pct=100.0,
            stage_timings_s=timings,
            total_time_s=round(time.perf_counter() - t_start, 3),
            used_gyro=used_gyro,
            created_at=dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        )
        (output_dir / "diagnostics.json").write_text(diag.model_dump_json(indent=2), encoding="utf-8")
        emit("done", 100, "OpenCV Stitcher complete.")
        return diag

    # Primary Engine: sphere-pro
    # 1. Feature Extraction
    emit("features", 15, f"Extracting multi-scale SIFT features from {n} frames...")
    t0 = time.perf_counter()
    features = [extract_features(img, idx, max_dim=1024) for idx, img in enumerate(images)]
    timings["features"] = round(time.perf_counter() - t0, 3)

    # 2. Pairwise Matching (gyro-guided + wraparound closure)
    emit("matching", 30, "Matching overlapping frame pairs & filtering outliers...")
    t0 = time.perf_counter()
    gyro_rots = gyro_rotations_from_shots(meta_dicts)
    candidate_pairs = select_candidate_pairs(gyro_rots, fov_est_deg=fov_est_median)

    matches = []
    for i, j in candidate_pairs:
        gyro_rel = None
        if gyro_rots[i] is not None and gyro_rots[j] is not None:
            gyro_rel = gyro_rots[i].T @ gyro_rots[j]  # type: ignore[union-attr]
        pm = match_pair(
            features[i],
            features[j],
            f_est_i=f_norm_init * max(features[i].width, features[i].height),
            f_est_j=f_norm_init * max(features[j].width, features[j].height),
            gyro_rel_R_ij=gyro_rel,
        )
        if pm is not None:
            matches.append(pm)

    # If gyro-guided matching found too few pairs (e.g. phone gyro drifted heavily), widen to all pairs
    if len(matches) < max(1, n // 2) and any(r is not None for r in gyro_rots):
        seen = {(m.i, m.j) for m in matches}
        for i in range(n):
            for j in range(i + 1, n):
                if (i, j) in seen:
                    continue
                pm = match_pair(
                    features[i],
                    features[j],
                    f_est_i=f_norm_init * max(features[i].width, features[i].height),
                    f_est_j=f_norm_init * max(features[j].width, features[j].height),
                    gyro_rel_R_ij=None,
                )
                if pm is not None:
                    matches.append(pm)
    timings["matching"] = round(time.perf_counter() - t0, 3)

    if len(matches) == 0:
        if used_gyro:
            warnings.append("No visual matches found; falling back purely to gyro poses.")
        else:
            raise RuntimeError(
                "Could not find visual matches between photos and no gyro metadata was provided."
            )

    # 3. Sparse Spherical Bundle Adjustment (with EXIF focal priority + 2-term k1/k2)
    emit("bundle", 38, "Running sparse 3D spherical bundle adjustment & lens calibration...")
    t0 = time.perf_counter()
    R_solved, f_norm_solved, k1_solved, k2_solved, b_metrics = solve_spherical_bundle(
        features=features,
        matches=matches,
        gyro_rots=gyro_rots,
        f_norm_init=f_norm_init,
        horizon_lock=config.horizon_lock,
    )
    timings["bundle"] = round(time.perf_counter() - t0, 3)

    if int(b_metrics.get("unmatched_shots", 0)) > 0:
        warnings.append(
            f"{b_metrics['unmatched_shots']} frame(s) lacked texture matches and were anchored via gyro."
        )

    f_per_shot = [f_norm_solved * max(img.shape[1], img.shape[0]) for img in images]
    mean_w = float(np.mean([img.shape[1] for img in images]))
    mean_f = float(np.mean(f_per_shot))
    solved_fov_deg = math.degrees(2.0 * math.atan(0.5 * mean_w / max(mean_f, 1.0)))

    # Auto-trim knees at bottom ~6% on single-ring ultra-wide spins (keep full frame on downward multi-ring spheres)
    has_downward_ring = any((m.pitch is not None and m.pitch < -20.0) for m in metas)
    effective_trim_pct = 0.0 if has_downward_ring else float(config.bottom_trim_pct)

    # 3b. Elastic Spherical Mesh Warping (APAP/CPW parallax absorption)
    parallax_refined = False
    if config.parallax_refine and len(matches) > 0:
        emit("elastic_mesh", 48, "Solving elastic spherical parallax meshes...")
        t0 = time.perf_counter()
        meshes = solve_elastic_spherical_meshes(
            features=features,
            matches=matches,
            R_solved=R_solved,
            f_per_shot=f_per_shot,
            k1=k1_solved,
            k2=k2_solved,
        )
        timings["elastic_mesh"] = round(time.perf_counter() - t0, 3)
        parallax_refined = True
    else:
        meshes = [None] * n  # type: ignore[list-item]

    # 4. Low-res Equirectangular Projection for Cyclic Exposure & GraphCut Seams
    small_w = 1024
    small_h = 512
    emit("exposure", 58, "Solving cyclic 360° RGB exposure & white-balance gains...")
    t0 = time.perf_counter()
    warped_small: list[np.ndarray] = []
    masks_small: list[np.ndarray] = []
    for idx, (img, R, f_px) in enumerate(zip(images, R_solved, f_per_shot)):
        ih, iw = img.shape[:2]
        s_scale = min(1.0, 720.0 / max(iw, ih))
        img_s = (
            cv2.resize(img, (max(1, int(iw * s_scale)), max(1, int(ih * s_scale))), interpolation=cv2.INTER_AREA)
            if s_scale < 1.0
            else img
        )
        mesh_s = meshes[idx] * s_scale if meshes[idx] is not None else None
        trim_s = int(round(img_s.shape[0] * (effective_trim_pct / 100.0)))
        ws, ms = warp_image_to_equirect(
            img_s,
            R,
            f_px * s_scale,
            k1_solved,
            small_w,
            small_h,
            erode_border_px=2,
            k2=k2_solved,
            mesh_shift_uv=mesh_s,
            bottom_trim_px=trim_s,
            interp=cv2.INTER_CUBIC,
        )
        warped_small.append(ws)
        masks_small.append(ms)

    gains_bgr = solve_cyclic_rgb_gains(warped_small, masks_small)
    comp_small = [
        apply_exposure_gain(ws, gains_bgr[i], ms)
        for i, (ws, ms) in enumerate(zip(warped_small, masks_small))
    ]
    if config.vignette_compensate:
        comp_small, block_gain_maps = apply_blocks_vignette_compensation(comp_small, masks_small)
    else:
        block_gain_maps = [None] * n
    timings["exposure"] = round(time.perf_counter() - t0, 3)

    # 5. Periodic 360° Wraparound Interior-Biased GraphCut Seam Finding
    emit("seams", 68, "Computing periodic GraphCut seams across 360° boundary...")
    t0 = time.perf_counter()
    owner_small = find_periodic_seams(comp_small, masks_small, method=config.seam_method)
    timings["seams"] = round(time.perf_counter() - t0, 3)

    # 5b. Bidirectional DIS Optical-Flow Seam-Corridor Morphing
    optical_flow_applied = False
    if config.parallax_refine and config.optical_flow_seams and n >= 2:
        emit("optical_flow", 76, "Morphing residual seam parallax via DIS optical flow...")
        t0 = time.perf_counter()
        flow_warps = compute_optical_flow_seam_warps(comp_small, masks_small, owner_small)
        timings["optical_flow"] = round(time.perf_counter() - t0, 3)
        optical_flow_applied = True
    else:
        flow_warps = [None] * n  # type: ignore[list-item]

    # 6. Full-Res Single-Pass Lanczos4 Streaming Warp + CUDA/CPU Multi-Band Blend
    gpu_info = get_gpu_status()
    blend_label = f"CUDA GPU ({gpu_info['name']})" if gpu_info.get("cuda") else "CPU"
    emit("blending", 84, f"Multi-band Laplacian blending on {blend_label} ({out_w}×{out_h})...")
    t0 = time.perf_counter()

    def full_res_provider(idx: int) -> tuple[np.ndarray, np.ndarray]:
        ih = images[idx].shape[0]
        trim_full = int(round(ih * (effective_trim_pct / 100.0)))
        w_full, m_full = warp_image_to_equirect(
            images[idx],
            R_solved[idx],
            f_per_shot[idx],
            k1_solved,
            out_w,
            out_h,
            erode_border_px=2,
            k2=k2_solved,
            mesh_shift_uv=meshes[idx],
            flow_shift_xy=flow_warps[idx],
            bottom_trim_px=trim_full,
            interp=cv2.INTER_LANCZOS4,
        )
        w_comp = apply_exposure_gain(w_full, gains_bgr[idx], m_full)
        gmap = block_gain_maps[idx]
        if gmap is not None:
            gmap_full = cv2.resize(gmap, (out_w, out_h), interpolation=cv2.INTER_LINEAR)
            w_comp = np.clip(w_comp.astype(np.float32) * gmap_full + 0.5, 0, 255).astype(np.uint8)
            w_comp[m_full == 0] = 0
        return w_comp, m_full

    blended_bgr, global_valid, used_gpu = blend_circular_multiband(
        num_images=n,
        image_provider=full_res_provider,
        owner_small=owner_small,
        out_w=out_w,
        out_h=out_h,
        num_bands=config.num_bands,
        use_gpu=True,
    )
    coverage_pct = round(100.0 * float(np.count_nonzero(global_valid > 128)) / float(out_w * out_h), 2)
    timings["blending"] = round(time.perf_counter() - t0, 3)

    # 7. Polar Cap Fill, Clarity Sharpening, & GPano Export
    emit("finishing", 95, "Synthesizing polar caps & embedding GPano 360° XMP metadata...")
    t0 = time.perf_counter()
    final_pano = fill_polar_caps(blended_bgr, global_valid, mode=config.polar_fill)
    if config.sharpen > 0:
        final_pano = apply_unsharp_mask(final_pano, amount=config.sharpen)
    wrap_delta, int_delta = _compute_seam_deltas(final_pano)

    _save_jpeg_with_gpano(output_dir / "panorama.jpg", final_pano, quality=96)

    prev_w = min(2048, out_w)
    prev_h = prev_w // 2
    preview_pano = (
        cv2.resize(final_pano, (prev_w, prev_h), interpolation=cv2.INTER_AREA)
        if (prev_w != out_w or prev_h != out_h)
        else final_pano
    )
    _save_jpeg_with_gpano(output_dir / "preview.jpg", preview_pano, quality=90)

    seams_overlay = render_seam_overlay(preview_pano, owner_small)
    cv2.imwrite(str(output_dir / "seams_overlay.jpg"), seams_overlay, [cv2.IMWRITE_JPEG_QUALITY, 88])
    timings["export"] = round(time.perf_counter() - t0, 3)

    diag = StitchDiagnostics(
        engine="sphere-pro",
        quality=config.quality,
        output_width=out_w,
        output_height=out_h,
        num_shots=n,
        aligned_shots=int(b_metrics.get("aligned_shots", n)),
        matched_pairs=len(matches),
        inlier_matches_total=sum(m.num_inliers for m in matches),
        rms_reproj_deg=float(b_metrics.get("rms_reproj_deg", 0.0)),
        rms_reproj_px=float(b_metrics.get("rms_reproj_px", 0.0)),
        focal_px_full=round(mean_f, 2),
        fov_h_deg=round(solved_fov_deg, 2),
        k1=round(k1_solved, 5),
        k2=round(k2_solved, 5),
        has_360_loop=bool(b_metrics.get("has_360_loop", False)),
        wrap_seam_delta=wrap_delta,
        interior_seam_delta=int_delta,
        coverage_pct=coverage_pct,
        parallax_refined=parallax_refined,
        optical_flow_applied=optical_flow_applied,
        used_gpu=used_gpu,
        gpu_name=str(gpu_info.get("name", "")) if used_gpu else "CPU",
        exposure_gains_bgr=[[round(float(v), 3) for v in row] for row in gains_bgr],
        stage_timings_s=timings,
        total_time_s=round(time.perf_counter() - t_start, 3),
        used_gyro=used_gyro,
        warnings=warnings,
        created_at=dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
    )
    (output_dir / "diagnostics.json").write_text(diag.model_dump_json(indent=2), encoding="utf-8")
    emit("done", 100, f"Seamless 360° panorama complete in {diag.total_time_s:.1f}s!")
    return diag
