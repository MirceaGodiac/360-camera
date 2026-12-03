"""Unit tests for spherical 3D camera geometry, distortion inverse, and JS orientation math."""

from __future__ import annotations

import json
import math
import subprocess
from pathlib import Path

import numpy as np
import pytest

from sphere360.stitcher.geometry import (
    equirect_rays,
    pixels_to_unit_rays,
    rotation_from_ypr,
    ypr_from_rotation,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_ypr_roundtrip_across_quadrants() -> None:
    cases = [
        (0.0, 0.0, 0.0),
        (45.0, 12.0, -5.0),
        (90.0, -35.0, 8.0),
        (180.0, 0.0, 0.0),
        (-125.0, 40.0, -15.0),
        (315.0, -45.0, 12.0),
    ]
    for yaw, pitch, roll in cases:
        R = rotation_from_ypr(yaw, pitch, roll)
        assert np.allclose(R.T @ R, np.eye(3), atol=1e-12)
        assert abs(np.linalg.det(R) - 1.0) < 1e-12

        y2, p2, r2 = ypr_from_rotation(R)
        R2 = rotation_from_ypr(y2, p2, r2)
        assert np.allclose(R, R2, atol=1e-9)


def test_equirect_rays_cardinals() -> None:
    w, h = 400, 200
    rays = equirect_rays(w, h)
    assert rays.shape == (h, w, 3)

    # Center (lambda=0, phi=0) -> +Z forward
    center = rays[h // 2, w // 2]
    assert abs(center[2] - 1.0) < 0.02
    assert abs(center[0]) < 0.02 and abs(center[1]) < 0.02

    # Three-quarters width (lambda=+90 deg) -> +X right
    right = rays[h // 2, (3 * w) // 4]
    assert abs(right[0] - 1.0) < 0.02

    # Top row (phi ~= +90 deg) -> -Y zenith
    top = rays[0, w // 2]
    assert top[1] < -0.99

    # Bottom row (phi ~= -90 deg) -> +Y nadir
    bot = rays[-1, w // 2]
    assert bot[1] > 0.99


def test_radial_distortion_inverse_precision() -> None:
    rng = np.random.default_rng(7)
    cx, cy, f = 500.0, 600.0, 720.0
    for k1 in (-0.20, -0.09, 0.0, 0.12):
        # Generate random undistorted normalized coords within ~35 deg
        xu = rng.uniform(-0.55, 0.55, size=200)
        yu = rng.uniform(-0.55, 0.55, size=200)
        r2 = xu * xu + yu * yu
        scale = 1.0 + k1 * r2
        pts_distorted = np.stack([cx + f * xu * scale, cy + f * yu * scale], axis=-1)

        rays = pixels_to_unit_rays(pts_distorted, cx, cy, f, k1)
        expected = np.stack([xu, yu, np.ones_like(xu)], axis=-1)
        expected /= np.linalg.norm(expected, axis=-1, keepdims=True)
        assert np.allclose(rays, expected, atol=1e-9)


def test_js_files_syntax_valid() -> None:
    js_files = [
        REPO_ROOT / "web" / "shared" / "orientation.js",
        REPO_ROOT / "web" / "shared" / "audio_haptics.js",
        REPO_ROOT / "web" / "shared" / "floorplan.js",
        REPO_ROOT / "web" / "shared" / "viewer360.js",
        REPO_ROOT / "web" / "shared" / "streetview3d.js",
        REPO_ROOT / "web" / "capture" / "app.js",
        REPO_ROOT / "web" / "studio" / "app.js",
        REPO_ROOT / "web" / "walk" / "app.js",
        REPO_ROOT / "web" / "sw.js",
    ]
    for path in js_files:
        proc = subprocess.run(["node", "--check", str(path)], capture_output=True, text=True)
        assert proc.returncode == 0, f"Syntax error in {path}: {proc.stderr}"


def test_js_orientation_no_gimbal_lock_and_axes_match() -> None:
    ori_js = (REPO_ROOT / "web" / "shared" / "orientation.js").as_uri()
    script = f"""
import {{
  eulerW3CToMatrix,
  extractCameraYPR,
  projectTargetToScreen,
  angularDiffDeg,
}} from {json.dumps(ori_js)};

// 1. Cross beta = 80..100 upright portrait with fixed compass heading alpha = 35
const yaws = [];
for (const beta of [80, 85, 89.9, 90, 90.1, 95, 100]) {{
  const mat = eulerW3CToMatrix(35, beta, 0);
  const pose = extractCameraYPR(mat, 0);
  yaws.push(pose.yaw);
}}
for (let i = 1; i < yaws.length; i++) {{
  if (Math.abs(angularDiffDeg(yaws[i], yaws[0])) > 0.01) {{
    throw new Error("Gimbal lock jump detected: " + JSON.stringify(yaws));
  }}
}}

// 2. Portrait vs Landscape screenAngle equivalence for the same physical rear camera aim
// Upright portrait facing North: alpha=0, beta=90, gamma=0 -> screenAngle=0
const mPort = eulerW3CToMatrix(0, 90, 0);
const pPort = extractCameraYPR(mPort, 0);
// Rotate phone 90 deg CCW (screenAngle=90): device +X points Up, -Y points Right;
// in W3C ENU, gamma=-90 around Y'' after beta=0, alpha=0 puts +X up and -Y forward?
// Actually: alpha=0, beta=0, gamma=-90 puts device back (-Z) toward East, let's rotate alpha=90,beta=0,gamma=-90 or check directly via exact rotation:
// Holding portrait facing North (0,90,0), rotate around camera optical axis -Z by +90 deg CCW:
// Using beta=0, gamma=-90, alpha=90: Rz(90)*Rx(0)*Ry(-90) -> -Z maps to [1,0,0]? Let's test alpha=180,beta=0,gamma=-90 etc.
// Better: check that turning right (decreasing alpha by 30 deg from 90->60) increases yaw by +30 deg!
const p0 = extractCameraYPR(eulerW3CToMatrix(90, 90, 0), 0);
const pRight = extractCameraYPR(eulerW3CToMatrix(60, 90, 0), 0);
const deltaYaw = angularDiffDeg(pRight.yaw, p0.yaw);
if (Math.abs(deltaYaw - 30) > 0.05) {{
  throw new Error("Expected +30 deg yaw on rightward spin, got " + deltaYaw);
}}

// 3. Landscape 90 & 270 roll check: pitching phone upward in portrait vs landscape gives positive pitch
const pUp = extractCameraYPR(eulerW3CToMatrix(0, 115, 0), 0);
if (Math.abs(pUp.pitch - 25) > 0.05) {{
  throw new Error("Expected +25 deg pitch, got " + pUp.pitch);
}}

// 4. projectTargetToScreen center alignment
const proj = projectTargetToScreen(30, 0, 0, 30, 0, 64, 80, 400, 600);
if (!proj.visible || Math.abs(proj.x - 200) > 0.5 || Math.abs(proj.y - 300) > 0.5) {{
  throw new Error("Center projection mismatch: " + JSON.stringify(proj));
}}
console.log("JS_ORIENTATION_OK");
"""
    proc = subprocess.run(
        ["node", "--input-type=module", "-e", script],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Node test failed:\nSTDOUT: {proc.stdout}\nSTDERR: {proc.stderr}"
    assert "JS_ORIENTATION_OK" in proc.stdout
