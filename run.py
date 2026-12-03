"""CLI launcher for SphereSpin 360: dual HTTP+HTTPS server, synthetic demo, and folder stitcher."""

from __future__ import annotations

import argparse
import asyncio
import shutil
import sys
from pathlib import Path

import uvicorn

from sphere360.config import CERTS_DIR, DATA_DIR, HTTP_PORT, HTTPS_PORT, QUALITY_PRESETS
from sphere360.models import ShotMeta, StitchConfig
from sphere360.network import (
    enable_windows_ansi,
    ensure_tls_certificates,
    get_adb_status,
    get_lan_ips,
    qr_to_terminal_ascii,
    setup_adb_reverse,
)
from sphere360.server import create_app
from sphere360.stitcher.pipeline import run_stitch_pipeline
from sphere360.stitcher.synthetic import render_synthetic_capture_set
from sphere360.storage import SessionStore


class _NoSignalServer(uvicorn.Server):
    """Allow running HTTP and HTTPS uvicorn servers side-by-side in one asyncio loop."""

    def install_signal_handlers(self) -> None:
        return


async def _serve_dual(
    http_port: int,
    https_port: int,
    cert_path: Path,
    key_path: Path,
) -> None:
    app = create_app(http_port=http_port, https_port=https_port)
    cfg_http = uvicorn.Config(
        app,
        host="0.0.0.0",
        port=http_port,
        log_level="warning",
        access_log=False,
    )
    cfg_https = uvicorn.Config(
        app,
        host="0.0.0.0",
        port=https_port,
        ssl_certfile=str(cert_path),
        ssl_keyfile=str(key_path),
        log_level="warning",
        access_log=False,
    )
    srv_http = _NoSignalServer(cfg_http)
    srv_https = _NoSignalServer(cfg_https)
    try:
        await asyncio.gather(srv_http.serve(), srv_https.serve())
    except asyncio.CancelledError:
        srv_http.should_exit = True
        srv_https.should_exit = True


def format_startup_banner(
    studio_url: str,
    capture_url: str,
    extra_ips: list[str],
    adb_msg: str,
    ca_path: Path,
    https_port: int = HTTPS_PORT,
    term_cols: int | None = None,
) -> str:
    """Format a compact startup banner placing the ANSI QR beside connection details."""
    if term_cols is None:
        term_cols = shutil.get_terminal_size((100, 30)).columns

    qr_lines = qr_to_terminal_ascii(capture_url, quiet_zone=1, use_ansi=True).splitlines()
    info_lines: list[str] = [
        "SphereSpin 360 — Swivel-Chair 360° Studio",
        "-" * 46,
        f"Studio:   {studio_url}",
        f"Phone:    {capture_url}",
    ]
    for extra_ip in extra_ips[:2]:
        info_lines.append(f"Alt IP:   https://{extra_ip}:{https_port}/capture")
    if adb_msg:
        info_lines.append(adb_msg)
    info_lines.extend(
        [
            "",
            "Scan QR with your phone camera (or open Studio",
            "in your browser for a large SVG QR).",
            "",
            "First Wi-Fi HTTPS visit: Advanced -> Proceed",
            f"or install Root CA ({ca_path.name}) in Studio.",
            "Press Ctrl+C to stop.",
        ]
    )

    if term_cols >= 74:
        # Fit cleanly inside the QR height (typically 18 rows) for compact terminal panes
        height = len(qr_lines)
        merged: list[str] = []
        top_pad = max(0, (height - len(info_lines)) // 2)
        for idx in range(height):
            info_idx = idx - top_pad
            right = info_lines[info_idx] if 0 <= info_idx < len(info_lines) else ""
            merged.append(f"{qr_lines[idx]}   {right}".rstrip())
        if len(info_lines) > height:
            for extra in info_lines[height:]:
                merged.append(extra)
        return "\n".join(merged)

    compact_header = [
        "SphereSpin 360",
        f"Studio: {studio_url}",
        f"Phone:  {capture_url}",
        "Scan QR (Advanced -> Proceed on 1st HTTPS visit):",
    ]
    return "\n".join([*compact_header, *qr_lines])


def cmd_serve(args: argparse.Namespace) -> int:
    enable_windows_ansi()
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass

    lan_ips = get_lan_ips()
    primary_ip = lan_ips[0] if lan_ips else "127.0.0.1"
    ca_path, cert_path, key_path = ensure_tls_certificates(CERTS_DIR, lan_ips)

    capture_url = f"https://{primary_ip}:{args.https_port}/capture"
    studio_url = f"http://localhost:{args.http_port}"

    adb_msg = ""
    if args.adb:
        res = setup_adb_reverse(args.http_port)
        if res.get("ok"):
            adb_msg = f"ADB USB:  {res['capture_url']}"
        else:
            adb_msg = f"ADB Note: {res.get('error')}"
    else:
        adb = get_adb_status()
        if adb.get("connected_count", 0) > 0:
            res = setup_adb_reverse(args.http_port)
            if res.get("ok"):
                adb_msg = f"ADB USB:  {res['capture_url']}"

    print(
        format_startup_banner(
            studio_url=studio_url,
            capture_url=capture_url,
            extra_ips=lan_ips[1:],
            adb_msg=adb_msg,
            ca_path=ca_path,
            https_port=args.https_port,
        ),
        flush=True,
    )

    try:
        asyncio.run(_serve_dual(args.http_port, args.https_port, cert_path, key_path))
    except KeyboardInterrupt:
        print("\nShutting down SphereSpin 360...")
    return 0


def cmd_demo(args: argparse.Namespace) -> int:
    out_dir = DATA_DIR / "demo_output"
    shots_dir = out_dir / "shots"
    print(f"Generating synthetic 360° room ({args.plan})...")
    shots, gt = render_synthetic_capture_set(
        plan_id=args.plan,
        out_dir=shots_dir,
        img_w=768,
        img_h=1024,
        k1=-0.09,
    )
    paths = [shots_dir / f"shot_{i:02d}.jpg" for i in range(len(shots))]
    metas = [m for _, m in shots]
    cfg = StitchConfig(quality=args.quality, engine=args.engine)

    print(f"Stitching {len(paths)} frames at {QUALITY_PRESETS[args.quality]['label']}...")
    diag = run_stitch_pipeline(
        paths,
        metas,
        out_dir,
        cfg,
        lambda s, p, msg: print(f"  [{p:3d}%] {s:10s} | {msg}"),
    )
    print("\n--- Diagnostics ---")
    print(f"  Output:            {out_dir / 'panorama.jpg'}")
    print(f"  Resolution:        {diag.output_width}x{diag.output_height}")
    print(f"  RMS Reprojection:  {diag.rms_reproj_px:.3f} px ({diag.rms_reproj_deg:.3f} deg)")
    print(f"  Solved FOV / k1:   {diag.fov_h_deg:.2f} deg (GT {gt['fov_h_deg']:.2f}) | k1={diag.k1:.4f} (GT {gt['k1']:.4f})")
    print(f"  360° Wrap Delta:   {diag.wrap_seam_delta:.2f} (interior median {diag.interior_seam_delta:.2f})")
    print(f"  Total Time:        {diag.total_time_s:.2f}s")
    return 0


def cmd_stitch(args: argparse.Namespace) -> int:
    folder = Path(args.folder).resolve()
    if not folder.is_dir():
        print(f"Error: folder not found: {folder}", file=sys.stderr)
        return 1
    exts = {".jpg", ".jpeg", ".png", ".webp"}
    paths = sorted([p for p in folder.iterdir() if p.suffix.lower() in exts])
    if len(paths) < 2:
        print(f"Error: found fewer than 2 images in {folder}", file=sys.stderr)
        return 1

    out_path = Path(args.output).resolve()
    out_dir = out_path.parent
    metas = [ShotMeta(index=i) for i in range(len(paths))]
    cfg = StitchConfig(quality=args.quality, engine=args.engine, polar_fill=args.polar_fill)

    diag = run_stitch_pipeline(
        paths,
        metas,
        out_dir,
        cfg,
        lambda s, p, msg: print(f"  [{p:3d}%] {s:10s} | {msg}"),
    )
    generated = out_dir / "panorama.jpg"
    if out_path != generated and generated.exists():
        out_path.write_bytes(generated.read_bytes())
    print(f"\nSaved 360° panorama -> {out_path} ({diag.output_width}x{diag.output_height}, RMS {diag.rms_reproj_px:.2f}px)")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="sphere360", description="SphereSpin 360 Server & Stitcher CLI")
    sub = parser.add_subparsers(dest="command")

    p_serve = sub.add_parser("serve", help="Start dual HTTP/HTTPS Laptop Studio & Phone Capture server")
    p_serve.add_argument("--http-port", type=int, default=HTTP_PORT)
    p_serve.add_argument("--https-port", type=int, default=HTTPS_PORT)
    p_serve.add_argument("--adb", action="store_true", help="Run adb reverse tunnel for USB Android")

    p_demo = sub.add_parser("demo", help="Generate and stitch a synthetic 360° swivel-chair room")
    p_demo.add_argument("--plan", default="swivel_12", choices=["swivel_12", "swivel_16", "sphere_28", "sphere_30"])
    p_demo.add_argument("--quality", default="fast", choices=list(QUALITY_PRESETS.keys()))
    p_demo.add_argument("--engine", default="sphere-pro", choices=["sphere-pro", "opencv-stitcher", "hugin"])

    p_stitch = sub.add_parser("stitch", help="Stitch a folder of photos into an equirectangular 360° JPEG")
    p_stitch.add_argument("folder", help="Directory containing source images")
    p_stitch.add_argument("-o", "--output", default="panorama_360.jpg", help="Output JPEG path")
    p_stitch.add_argument("--quality", default="high", choices=list(QUALITY_PRESETS.keys()))
    p_stitch.add_argument("--engine", default="sphere-pro", choices=["sphere-pro", "opencv-stitcher", "hugin"])
    p_stitch.add_argument("--polar-fill", default="smooth", choices=["smooth", "raw"])

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    if not raw_argv or raw_argv[0].startswith("-"):
        raw_argv = ["serve", *raw_argv]
    args = parser.parse_args(raw_argv)

    if args.command == "demo":
        return cmd_demo(args)
    if args.command == "stitch":
        return cmd_stitch(args)
    return cmd_serve(args)


if __name__ == "__main__":
    raise SystemExit(main())
