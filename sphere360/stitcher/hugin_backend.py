"""Optional external open-source stitching engines: Hugin CLI and OpenCV cv2.Stitcher."""

from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
from pathlib import Path

import cv2
import numpy as np


def detect_hugin_tools() -> dict[str, object]:
    """Detect whether Hugin CLI tools (pto_gen, cpfind, autooptimiser, nona, enblend) exist."""
    tools = ["pto_gen", "cpfind", "autooptimiser", "nona", "enblend"]
    search_dirs = [
        Path(r"C:\Program Files\Hugin\bin"),
        Path(r"C:\Program Files (x86)\Hugin\bin"),
    ]
    resolved: dict[str, str | None] = {}
    for t in tools:
        found = shutil.which(t)
        if not found:
            for d in search_dirs:
                cand = d / f"{t}.exe"
                if cand.exists():
                    found = str(cand)
                    break
        resolved[t] = found

    available = all(v is not None for v in resolved.values())
    return {"available": available, "tools": resolved}


def stitch_with_hugin(
    image_paths: list[Path],
    out_w: int,
    out_h: int,
    hfov_deg: float = 65.0,
) -> np.ndarray:
    """Invoke the Hugin CLI toolchain with `enblend --wrap=horizontal`."""
    info = detect_hugin_tools()
    if not info["available"]:
        raise RuntimeError(
            "Hugin CLI tools (pto_gen, cpfind, autooptimiser, nona, enblend) are not installed."
        )
    tools: dict[str, str] = info["tools"]  # type: ignore[assignment]

    with tempfile.TemporaryDirectory(prefix="sphere360_hugin_") as tmpdir:
        tmp = Path(tmpdir)
        pto = tmp / "project.pto"
        pto_cp = tmp / "project_cp.pto"
        pto_opt = tmp / "project_opt.pto"
        out_tif = tmp / "pano.tif"

        subprocess.run(
            [tools["pto_gen"], "-o", str(pto), "-f", str(round(hfov_deg, 2)), *[str(p) for p in image_paths]],
            check=True,
            capture_output=True,
        )
        subprocess.run(
            [tools["cpfind"], "--multirow", "--celeste", "-o", str(pto_cp), str(pto)],
            check=True,
            capture_output=True,
        )
        subprocess.run(
            [tools["autooptimiser"], "-a", "-m", "-l", "-s", "-o", str(pto_opt), str(pto_cp)],
            check=True,
            capture_output=True,
        )
        # Set equirectangular output canvas size via pano_modify if available, else scale final tif
        pano_modify = shutil.which("pano_modify")
        if pano_modify:
            subprocess.run(
                [pano_modify, "-p", "2", f"--canvas={out_w}x{out_h}", "-o", str(pto_opt), str(pto_opt)],
                check=True,
                capture_output=True,
            )
        prefix = tmp / "remapped_"
        subprocess.run(
            [tools["nona"], "-m", "TIFF_m", "-o", str(prefix), str(pto_opt)],
            check=True,
            capture_output=True,
        )
        tifs = sorted(tmp.glob("remapped_*.tif"))
        if not tifs:
            raise RuntimeError("Hugin nona produced no remapped tiles.")
        subprocess.run(
            [tools["enblend"], "--wrap=horizontal", "-o", str(out_tif), *[str(t) for t in tifs]],
            check=True,
            capture_output=True,
        )
        pano = cv2.imread(str(out_tif), cv2.IMREAD_COLOR)
        if pano is None:
            raise RuntimeError("Failed to read Hugin enblend output.")
        if pano.shape[1] != out_w or pano.shape[0] != out_h:
            pano = cv2.resize(pano, (out_w, out_h), interpolation=cv2.INTER_AREA)
        return pano


def stitch_with_opencv_stitcher(
    images_bgr: list[np.ndarray],
    out_w: int,
    out_h: int,
) -> np.ndarray:
    """Comparison engine using OpenCV's built-in `cv2.Stitcher_create(PANORAMA)`."""
    # Downscale slightly if images are huge so high-level Stitcher completes comfortably
    scaled = []
    for img in images_bgr:
        h, w = img.shape[:2]
        s = min(1.0, 1280.0 / max(w, h))
        if s < 1.0:
            scaled.append(cv2.resize(img, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA))
        else:
            scaled.append(img)

    stitcher = cv2.Stitcher_create(cv2.Stitcher_PANORAMA)
    status, pano = stitcher.stitch(scaled)
    if status != cv2.Stitcher_OK or pano is None:
        raise RuntimeError(f"OpenCV Stitcher failed with status code {status}")

    # Embed into 2:1 equirectangular canvas preserving aspect ratio
    ph, pw = pano.shape[:2]
    canvas = np.zeros((out_h, out_w, 3), dtype=np.uint8)
    scale = min(out_w / float(pw), out_h / float(ph))
    nw = max(1, int(round(pw * scale)))
    nh = max(1, int(round(ph * scale)))
    resized = cv2.resize(pano, (nw, nh), interpolation=cv2.INTER_AREA)
    y0 = (out_h - nh) // 2
    x0 = (out_w - nw) // 2
    canvas[y0 : y0 + nh, x0 : x0 + nw] = resized
    return canvas
