"""Tests for EXIF-first focal estimation, (k1, k2) distortion, CUDA blending, and parallax refinement."""

from __future__ import annotations

import math

import cv2
import numpy as np
import pytest

from sphere360.stitcher.blender import blend_circular_multiband, get_gpu_status
from sphere360.stitcher.features import ImageFeatures, PairMatch
from sphere360.stitcher.geometry import (
    estimate_initial_focal,
    pixels_to_unit_rays,
    rotation_from_ypr,
)
from sphere360.stitcher.parallax import (
    compute_optical_flow_seam_warps,
    solve_elastic_spherical_meshes,
)


def test_exif_focal_wins_over_browser_guess() -> None:
    f_exif_only = estimate_initial_focal(3024, 4032, fov_h_deg=None, focal_35mm=13.0)
    f_with_guess = estimate_initial_focal(3024, 4032, fov_h_deg=62.0, focal_35mm=13.0)
    assert abs(f_exif_only - f_with_guess) < 1e-6
    assert abs(f_with_guess - 1514.33) < 1.0


def test_k1_k2_radial_distortion_inverse_precision() -> None:
    rng = np.random.default_rng(19)
    cx, cy, f = 1500.0, 2000.0, 1800.0
    for k1, k2 in ((-0.12, 0.04), (0.15, -0.05), (-0.08, -0.02)):
        xu = rng.uniform(-0.48, 0.48, size=250)
        yu = rng.uniform(-0.48, 0.48, size=250)
        r2 = xu * xu + yu * yu
        scale = 1.0 + k1 * r2 + k2 * (r2 * r2)
        pts_d = np.stack([cx + f * xu * scale, cy + f * yu * scale], axis=-1)

        rays = pixels_to_unit_rays(pts_d, cx, cy, f, k1, k2)
        expected = np.stack([xu, yu, np.ones_like(xu)], axis=-1)
        expected /= np.linalg.norm(expected, axis=-1, keepdims=True)
        assert np.allclose(rays, expected, atol=1e-9)


def test_cuda_blender_matches_cpu_blender() -> None:
    gpu = get_gpu_status()
    if not gpu.get("cuda"):
        pytest.skip("CUDA GPU not present")

    out_w, out_h = 512, 256
    rng = np.random.default_rng(5)
    base = rng.integers(30, 220, (out_h, out_w, 3), dtype=np.uint8)
    imgs = []
    masks = []
    owner = np.full((out_h // 2, out_w // 2), -1, dtype=np.int32)
    for i in range(4):
        m = np.zeros((out_h, out_w), dtype=np.uint8)
        x0 = (i * 128 - 24) % out_w
        for dx in range(176):
            m[32:224, (x0 + dx) % out_w] = 255
        im = np.clip(base.astype(np.int16) + (i - 1) * 10, 0, 255).astype(np.uint8)
        im[m == 0] = 0
        imgs.append(im)
        masks.append(m)

        ox0 = (i * 64) % (out_w // 2)
        for dx in range(64):
            owner[16:112, (ox0 + dx) % (out_w // 2)] = i

    out_cpu, gv_cpu, used_cpu = blend_circular_multiband(
        4, lambda idx: (imgs[idx], masks[idx]), owner, out_w, out_h, num_bands=5, use_gpu=False
    )
    out_gpu, gv_gpu, used_gpu = blend_circular_multiband(
        4, lambda idx: (imgs[idx], masks[idx]), owner, out_w, out_h, num_bands=5, use_gpu=True
    )

    assert used_cpu is False
    assert used_gpu is True
    assert np.array_equal(gv_cpu, gv_gpu)
    valid = gv_cpu > 128
    mae = float(np.mean(np.abs(out_cpu[valid].astype(np.float32) - out_gpu[valid].astype(np.float32))))
    assert mae < 1.5


def test_elastic_mesh_and_optical_flow_reduce_seam_error() -> None:
    # 1. Elastic mesh pulls foreground parallax correspondences toward midpoint
    w, h = 400, 500
    f = 420.0
    R0 = rotation_from_ypr(0.0, 0.0, 0.0)
    R1 = rotation_from_ypr(25.0, 0.0, 0.0)
    # Create synthetic grid of keypoints seen identically at center except lower region shifted by +12px parallax
    gx, gy = np.meshgrid(np.linspace(220, 380, 5), np.linspace(60, 440, 8))
    pts0 = np.stack([gx.ravel(), gy.ravel()], axis=-1)
    # Project pts0 -> world -> cam1, then inject foreground parallax shift in bottom half
    r0 = pixels_to_unit_rays(pts0, 0.5 * (w - 1), 0.5 * (h - 1), f, 0.0, 0.0)
    cam1 = (r0 @ R0.T) @ R1
    u1 = 0.5 * (w - 1) + f * (cam1[:, 0] / cam1[:, 2])
    v1 = 0.5 * (h - 1) + f * (cam1[:, 1] / cam1[:, 2])
    shift = np.where(pts0[:, 1] > 260, 10.0, 0.0)
    pts1 = np.stack([u1 + shift, v1], axis=-1)

    f0 = ImageFeatures(index=0, width=w, height=h, scale=1.0, kpts_xy=pts0, descriptors=np.zeros((0, 128), np.float32))
    f1 = ImageFeatures(index=1, width=w, height=h, scale=1.0, kpts_xy=pts1, descriptors=np.zeros((0, 128), np.float32))
    pm = PairMatch(i=0, j=1, pts_i=pts0, pts_j=pts1, num_inliers=len(pts0), score=10.0)

    meshes = solve_elastic_spherical_meshes([f0, f1], [pm], [R0, R1], [f, f], 0.0, 0.0)
    assert len(meshes) == 2
    # Bottom region of mesh 0 and mesh 1 should exhibit opposite horizontal corrective shifts
    assert float(np.mean(meshes[0][-3:, -3:, 0])) < -1.5
    assert float(np.mean(meshes[1][-3:, :3, 0])) > 1.5

    # 2. Optical flow seam warps align a 6px parallax-shifted textured overlap along seam
    sh, sw = 180, 320
    yy, xx = np.meshgrid(np.arange(sh), np.arange(sw), indexing="ij")
    tex = (127.5 + 80.0 * np.sin(xx * 0.25) * np.cos(yy * 0.22)).astype(np.uint8)
    img_a = np.stack([tex, tex, tex], axis=-1)
    # Shift img_b horizontally by 6 pixels to simulate parallax discrepancy
    img_b = np.roll(img_a, 6, axis=1)
    mask_a = np.zeros((sh, sw), dtype=np.uint8); mask_a[20:160, 20:220] = 255
    mask_b = np.zeros((sh, sw), dtype=np.uint8); mask_b[20:160, 100:300] = 255
    owner = np.full((sh, sw), -1, dtype=np.int32)
    owner[20:160, 20:160] = 0
    owner[20:160, 160:300] = 1

    warps = compute_optical_flow_seam_warps([img_a, img_b], [mask_a, mask_b], owner, corridor_px=36)
    gx_f, gy_f = np.meshgrid(np.arange(sw, dtype=np.float32), np.arange(sh, dtype=np.float32))
    wa = cv2.remap(img_a, gx_f + warps[0][..., 0], gy_f + warps[0][..., 1], cv2.INTER_LINEAR)
    wb = cv2.remap(img_b, gx_f + warps[1][..., 0], gy_f + warps[1][..., 1], cv2.INTER_LINEAR)

    seam_band = (owner[20:160, 152:168] >= 0)
    err_before = float(np.mean(np.abs(img_a[20:160, 152:168].astype(np.float32) - img_b[20:160, 152:168].astype(np.float32))))
    err_after = float(np.mean(np.abs(wa[20:160, 152:168].astype(np.float32) - wb[20:160, 152:168].astype(np.float32))))
    assert seam_band.any()
    assert err_after < err_before * 0.45
