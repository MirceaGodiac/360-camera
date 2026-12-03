<img src="assets/icon.svg" width="64" height="64" alt="">

# SphereSpin 360

Gyro-guided swivel-chair 360° phone capture PWA paired with a laptop companion Studio, GPU-accelerated parallax-free stitcher, interactive 3D Street View Walker, and drop-in Angular tour component.

## Features

- **Zero-Gimbal-Lock Capture PWA (`/capture`)**: Real-time AR 3D target dots, horizon level indicator, gyro motion-stability auto-shutter (`< 4.8°/s`), auto CW/CCW spin detection, ghost overlap overlay, background async uploads, and built-in **4-Aisle Office Tour Mode** with **`Done → Next`** sequential background stitching.
- **Parallax-Free 8K / 12K Laptop Stitcher (`sphere-pro`)**:
  - Root-SIFT + USAC_MAGSAC + 2-point Kabsch spherical RANSAC matching (with all-pairs fallback when shooting without gyro)
  - EXIF-first 2-stage sparse spherical bundle adjustment jointly calibrating 3D rotations, focal length, gravity horizon lock, and 2-term radial distortion `(k1, k2)`
  - `16×12` sparse biharmonic **elastic spherical meshes** + bidirectional **DIS optical-flow seam-corridor morphing** to eliminate close-object parallax
  - Linear-light cyclic 360° RGB exposure & vignette compensation + periodic `GraphCutSeamFinder`
  - **PyTorch CUDA GPU** (with automatic CPU fallback) circular mask-normalized multi-band Laplacian pyramid blender up to `8192×4096` (Ultra) and `12288×6144` (Master), circular strip-median polar dome synthesis, unsharp mask, and Google `GPano` XMP metadata
- **Interactive Studio (`/` & `/studio`)**: QR pairing + self-signed SAN cert generator + ADB USB tunnel helper, live phone gyro radar over WebSocket, progressive full-res WebGL2 anisotropic Street View / Little Planet / Flat 2:1 viewer, Seam Inspector overlay, and 4-aisle floor-plan manager.
- **Browser 3D Street View Walker (`/walk`) & Auto-Heading Alignment**: Dual-texture spherical dolly-morph transitions, 3D floor hotspots + hovering floor cursor, rotating compass dial, interactive floor-plan minimap with live FOV cone, and cross-panorama SIFT + ceiling-Manhattan heading calibration + `?roll_north=1` ZIP exporter.
- **Drop-In Angular Standalone Component ([exports/angular-office-walker/](exports/angular-office-walker/README.md))**: Zero-dependency `<app-office-walker>` package (Angular 15–20+, `OnPush`, `NgZone`) automatically included inside exported tour bundles.

## Quick Start

```powershell
pip install -e .
python run.py
```

Or double-click / run `.\start.ps1`.

- **Laptop Studio**: open `http://localhost:8080`
- **3D Street View Walker**: open `http://localhost:8080/walk`
- **Phone over Wi-Fi**: scan the printed QR code (`https://<LAN-IP>:8443/capture`).
  - *First visit*: accept the laptop's local self-signed HTTPS certificate (**Advanced → Proceed** or **Trust CA Cert** from Studio) — HTTPS is required by mobile browsers for camera + gyroscope sensors.
- **Android over USB (No Cert Warning)**: enable USB Debugging on your phone, connect via USB, click **Connect Android over USB (ADB)** in Studio (or run `python run.py --adb`), then open `http://localhost:8080/capture` on Chrome Android.

## Swivel-Chair Tips for Seamless Results

1. Keep the phone camera near your body's pivot axis rather than holding it at arm's length to minimize foreground parallax.
2. Wait half a second at each floating cyan orb until it turns emerald and auto-snaps cleanly.
3. For tight indoor rooms with close desks or doorways, use **Swivel Ultra (16 shots)** or **Full Sphere (28/30 shots)**.

## CLI Usage

```powershell
# Generate & stitch a synthetic 3D room demo
python run.py demo --plan swivel_12 --quality high

# Stitch any folder of photos into a GPano 360° JPEG
python run.py stitch path\to\photos -o my_360.jpg --quality high
```

## Optional Hugin Engine

If [Hugin](https://hugin.sourceforge.io/) (`pto_gen`, `cpfind`, `autooptimiser`, `nona`, `enblend`) is installed on your PATH or under `C:\Program Files\Hugin\bin`, SphereSpin 360 unlocks `Hugin + Enblend` in Studio and CLI (`--engine hugin`).
