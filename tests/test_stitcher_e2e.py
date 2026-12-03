"""End-to-end 360° stitching accuracy, wrap continuity, blank-wall, sphere, and no-gyro tests."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from sphere360.models import ShotMeta, StitchConfig
from sphere360.stitcher.pipeline import run_stitch_pipeline
from sphere360.stitcher.seams import find_periodic_seams
from sphere360.stitcher.synthetic import render_synthetic_capture_set
from sphere360.stitcher.xmp import read_gpano_xmp


def _assert_rich_horizon(pano: np.ndarray) -> None:
    h = pano.shape[0]
    mid = pano[h // 3 : (2 * h) // 3]
    assert float(mid.mean()) > 70.0
    assert float(mid.std()) > 25.0
    # Allow rare JPEG-quantized deep shadow pixels (e.g. dark wood seams) while catching any seam gap/black band
    assert int(np.count_nonzero(np.all(mid == 0, axis=2))) < 20


def _write_shots_to_dir(shots: list[tuple[np.ndarray, ShotMeta]], directory: Path) -> tuple[list[Path], list[ShotMeta]]:
    directory.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    metas: list[ShotMeta] = []
    for idx, (bgr, meta) in enumerate(shots):
        p = directory / f"shot_{idx:02d}.jpg"
        cv2.imwrite(str(p), bgr, [cv2.IMWRITE_JPEG_QUALITY, 94])
        paths.append(p)
        metas.append(meta)
    return paths, metas


def test_swivel_12_hard_conditions_seamless(tmp_path: Path) -> None:
    shots, gt = render_synthetic_capture_set(
        plan_id="swivel_12",
        img_w=768,
        img_h=1024,
        fov_h_deg=64.0,
        k1=-0.10,
        add_exposure_drift=True,
        add_vignette=True,
        gyro_noise_deg=2.5,
        seed=11,
    )
    # Deliberately perturb initial FOV hint by ~15% to verify loop-closure focal self-calibration!
    for _, meta in shots:
        meta.fov_h_deg = 74.0

    paths, metas = _write_shots_to_dir(shots, tmp_path / "shots")
    out_dir = tmp_path / "out"
    diag = run_stitch_pipeline(paths, metas, out_dir, StitchConfig(quality="fast"))

    pano_path = out_dir / "panorama.jpg"
    assert pano_path.exists()
    pano = cv2.imread(str(pano_path), cv2.IMREAD_COLOR)
    assert pano is not None
    assert pano.shape == (1024, 2048, 3)
    _assert_rich_horizon(pano)

    # Alignment & calibration precision
    assert diag.rms_reproj_px < 1.5
    assert diag.rms_reproj_deg < 0.25
    assert abs(diag.fov_h_deg - gt["fov_h_deg"]) / gt["fov_h_deg"] < 0.04
    assert diag.has_360_loop is True

    # 360° horizontal wraparound seam continuity (col 0 vs col W-1)
    assert diag.wrap_seam_delta < 6.0

    # GPano XMP verification
    xmp = read_gpano_xmp(pano_path.read_bytes())
    assert xmp is not None
    assert xmp["ProjectionType"] == "equirectangular"
    assert xmp["FullPanoWidthPixels"] == 2048
    assert xmp["FullPanoHeightPixels"] == 1024

    # Smooth zenith/nadir polar fill leaves no pure-black holes
    assert int(np.min(pano[0:20])) > 10
    assert int(np.min(pano[-20:])) > 10


def test_blank_white_wall_resilience(tmp_path: Path) -> None:
    shots, _ = render_synthetic_capture_set(
        plan_id="swivel_12",
        img_w=640,
        img_h=854,
        k1=-0.06,
        blank_shot_index=5,
        seed=23,
    )
    paths, metas = _write_shots_to_dir(shots, tmp_path / "shots")
    out_dir = tmp_path / "out"
    diag = run_stitch_pipeline(paths, metas, out_dir, StitchConfig(quality="fast"))

    assert (out_dir / "panorama.jpg").exists()
    assert diag.aligned_shots == 12
    assert any("lacked texture matches" in w for w in diag.warnings)


def test_full_sphere_30_coverage_and_precision(tmp_path: Path) -> None:
    shots, _ = render_synthetic_capture_set(
        plan_id="sphere_30",
        img_w=640,
        img_h=854,
        fov_h_deg=66.0,
        k1=-0.07,
        gyro_noise_deg=1.8,
        seed=31,
    )
    paths, metas = _write_shots_to_dir(shots, tmp_path / "shots")
    out_dir = tmp_path / "out"
    diag = run_stitch_pipeline(paths, metas, out_dir, StitchConfig(quality="fast"))

    assert diag.coverage_pct > 98.0
    assert diag.rms_reproj_px < 2.0
    assert diag.wrap_seam_delta < 6.0
    pano = cv2.imread(str(out_dir / "panorama.jpg"), cv2.IMREAD_COLOR)
    assert pano is not None
    _assert_rich_horizon(pano)


def test_no_gyro_photos_fallback_stitch(tmp_path: Path) -> None:
    shots, _ = render_synthetic_capture_set(
        plan_id="swivel_12",
        img_w=640,
        img_h=854,
        fov_h_deg=64.0,
        k1=-0.05,
        seed=47,
    )
    # Strip all gyro metadata (simulating raw DSLR/gallery upload)
    stripped: list[tuple[np.ndarray, ShotMeta]] = [
        (bgr, ShotMeta(index=i, has_gyro=False)) for i, (bgr, _) in enumerate(shots)
    ]
    paths, metas = _write_shots_to_dir(stripped, tmp_path / "shots")
    out_dir = tmp_path / "out"
    diag = run_stitch_pipeline(paths, metas, out_dir, StitchConfig(quality="fast"))

    assert diag.used_gyro is False
    assert diag.aligned_shots == 12
    assert diag.rms_reproj_px < 1.5
    assert diag.wrap_seam_delta < 6.0
    pano = cv2.imread(str(out_dir / "panorama.jpg"), cv2.IMREAD_COLOR)
    assert pano is not None
    _assert_rich_horizon(pano)


def test_periodic_seam_owner_matches_valid_masks() -> None:
    h, w = 128, 256
    imgs = []
    masks = []
    for i in range(4):
        img = np.full((h, w, 3), 100 + i * 25, dtype=np.uint8)
        m = np.zeros((h, w), dtype=np.uint8)
        x0 = (i * 64 - 20) % w
        for dx in range(104):
            m[24:104, (x0 + dx) % w] = 255
        imgs.append(img)
        masks.append(m)

    owner = find_periodic_seams(imgs, masks, method="graphcut")
    for idx, mask in enumerate(masks):
        owned = owner == idx
        assert np.any(owned), f"Image {idx} should own part of the ring"
        assert np.all(mask[owned] > 128)
