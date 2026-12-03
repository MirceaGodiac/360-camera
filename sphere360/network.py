"""LAN discovery, local Root CA + SAN TLS cert generation, OpenCV QR rendering, and ADB helper."""

from __future__ import annotations

import ctypes
import datetime as dt
import ipaddress
import os
import shutil
import socket
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import rsa
from cryptography.x509.oid import ExtendedKeyUsageOID, NameOID


def get_lan_ips() -> list[str]:
    """Return prioritized non-loopback, non-link-local IPv4 addresses for this machine."""
    found: list[str] = []

    # Primary outbound interface probe (never actually sends packets)
    for target in ("8.8.8.8", "10.255.255.255", "192.168.1.1"):
        try:
            with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
                s.settimeout(0.2)
                s.connect((target, 80))
                ip = s.getsockname()[0]
                if _is_usable_lan_ip(ip) and ip not in found:
                    found.append(ip)
        except OSError:
            pass

    # Enumerate host interface addresses
    try:
        for info in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET):
            ip = str(info[4][0])
            if _is_usable_lan_ip(ip) and ip not in found:
                found.append(ip)
    except OSError:
        pass

    return found


def _is_usable_lan_ip(ip: str) -> bool:
    try:
        addr = ipaddress.IPv4Address(ip)
    except ValueError:
        return False
    return not (addr.is_loopback or addr.is_link_local or addr.is_unspecified or addr.is_multicast)


def _generate_private_key() -> rsa.RSAPrivateKey:
    return rsa.generate_private_key(public_exponent=65537, key_size=2048)


def _ensure_root_ca(certs_dir: Path) -> tuple[x509.Certificate, rsa.RSAPrivateKey, Path]:
    ca_cert_path = certs_dir / "ca.crt"
    ca_key_path = certs_dir / "ca.key"
    now = dt.datetime.now(dt.timezone.utc)

    if ca_cert_path.exists() and ca_key_path.exists():
        try:
            cert = x509.load_pem_x509_certificate(ca_cert_path.read_bytes())
            key = serialization.load_pem_private_key(ca_key_path.read_bytes(), password=None)
            if isinstance(key, rsa.RSAPrivateKey) and cert.not_valid_after_utc > now + dt.timedelta(days=30):
                return cert, key, ca_cert_path
        except Exception:
            pass

    ca_key = _generate_private_key()
    subject = issuer = x509.Name(
        [
            x509.NameAttribute(NameOID.COUNTRY_NAME, "US"),
            x509.NameAttribute(NameOID.ORGANIZATION_NAME, "SphereSpin 360 Local CA"),
            x509.NameAttribute(NameOID.COMMON_NAME, "SphereSpin 360 Local Root CA"),
        ]
    )
    ca_cert = (
        x509.CertificateBuilder()
        .subject_name(subject)
        .issuer_name(issuer)
        .public_key(ca_key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - dt.timedelta(minutes=5))
        .not_valid_after(now + dt.timedelta(days=3650))
        .add_extension(x509.BasicConstraints(ca=True, path_length=0), critical=True)
        .add_extension(
            x509.KeyUsage(
                digital_signature=True,
                content_commitment=False,
                key_encipherment=False,
                data_encipherment=False,
                key_agreement=False,
                key_cert_sign=True,
                crl_sign=True,
                encipher_only=False,
                decipher_only=False,
            ),
            critical=True,
        )
        .add_extension(
            x509.SubjectKeyIdentifier.from_public_key(ca_key.public_key()), critical=False
        )
        .sign(ca_key, hashes.SHA256())
    )

    ca_key_path.write_bytes(
        ca_key.private_bytes(
            encoding=serialization.Encoding.PEM,
            format=serialization.PrivateFormat.TraditionalOpenSSL,
            encryption_algorithm=serialization.NoEncryption(),
        )
    )
    ca_cert_path.write_bytes(ca_cert.public_bytes(serialization.Encoding.PEM))
    return ca_cert, ca_key, ca_cert_path


def _cert_covers_sans(cert_path: Path, expected_ips: set[str], expected_dns: set[str]) -> bool:
    try:
        cert = x509.load_pem_x509_certificate(cert_path.read_bytes())
        now = dt.datetime.now(dt.timezone.utc)
        if cert.not_valid_after_utc <= now + dt.timedelta(days=30):
            return False
        san = cert.extensions.get_extension_for_class(x509.SubjectAlternativeName).value
        cert_ips = {str(ip) for ip in san.get_values_for_type(x509.IPAddress)}
        cert_dns = set(san.get_values_for_type(x509.DNSName))
        return expected_ips.issubset(cert_ips) and expected_dns.issubset(cert_dns)
    except Exception:
        return False


def ensure_tls_certificates(certs_dir: Path, lan_ips: list[str] | None = None) -> tuple[Path, Path, Path]:
    """Generate persistent Root CA + server cert covering localhost and all current LAN IPs."""
    certs_dir.mkdir(parents=True, exist_ok=True)
    if lan_ips is None:
        lan_ips = get_lan_ips()

    ca_cert, ca_key, ca_cert_path = _ensure_root_ca(certs_dir)
    server_cert_path = certs_dir / "server.crt"
    server_key_path = certs_dir / "server.key"

    hostname = socket.gethostname()
    expected_ips = {"127.0.0.1", *lan_ips}
    expected_dns = {"localhost"}
    if hostname:
        expected_dns.add(hostname)
        if not hostname.endswith(".local"):
            expected_dns.add(f"{hostname}.local")

    if server_cert_path.exists() and server_key_path.exists():
        if _cert_covers_sans(server_cert_path, expected_ips, expected_dns):
            return ca_cert_path, server_cert_path, server_key_path

    now = dt.datetime.now(dt.timezone.utc)
    server_key = _generate_private_key()
    subject = x509.Name(
        [
            x509.NameAttribute(NameOID.ORGANIZATION_NAME, "SphereSpin 360"),
            x509.NameAttribute(NameOID.COMMON_NAME, lan_ips[0] if lan_ips else "localhost"),
        ]
    )

    san_entries: list[x509.GeneralName] = [x509.DNSName(d) for d in sorted(expected_dns)]
    for ip in sorted(expected_ips):
        san_entries.append(x509.IPAddress(ipaddress.ip_address(ip)))

    server_cert = (
        x509.CertificateBuilder()
        .subject_name(subject)
        .issuer_name(ca_cert.subject)
        .public_key(server_key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - dt.timedelta(minutes=5))
        .not_valid_after(now + dt.timedelta(days=825))
        .add_extension(x509.BasicConstraints(ca=False, path_length=None), critical=True)
        .add_extension(
            x509.KeyUsage(
                digital_signature=True,
                content_commitment=False,
                key_encipherment=True,
                data_encipherment=False,
                key_agreement=False,
                key_cert_sign=False,
                crl_sign=False,
                encipher_only=False,
                decipher_only=False,
            ),
            critical=True,
        )
        .add_extension(
            x509.ExtendedKeyUsage([ExtendedKeyUsageOID.SERVER_AUTH]), critical=False
        )
        .add_extension(x509.SubjectAlternativeName(san_entries), critical=False)
        .add_extension(
            x509.AuthorityKeyIdentifier.from_issuer_public_key(ca_key.public_key()),
            critical=False,
        )
        .sign(ca_key, hashes.SHA256())
    )

    server_key_path.write_bytes(
        server_key.private_bytes(
            encoding=serialization.Encoding.PEM,
            format=serialization.PrivateFormat.TraditionalOpenSSL,
            encryption_algorithm=serialization.NoEncryption(),
        )
    )
    server_cert_path.write_bytes(server_cert.public_bytes(serialization.Encoding.PEM))
    return ca_cert_path, server_cert_path, server_key_path


def generate_qr_matrix(text: str, quiet_zone: int = 2) -> np.ndarray:
    """Return a 2D uint8 QR matrix (0=dark, 255=light) using OpenCV's built-in QRCodeEncoder."""
    encoder = cv2.QRCodeEncoder.create()
    raw = encoder.encode(text)
    if quiet_zone > 0:
        return np.pad(raw, quiet_zone, mode="constant", constant_values=255)
    return raw


def qr_to_svg(text: str, size_px: int = 220) -> str:
    """Render a crisp SVG QR code with no external qrcode library."""
    mat = generate_qr_matrix(text, quiet_zone=2)
    n = int(mat.shape[0])
    dark_paths: list[str] = []
    for y in range(n):
        row = mat[y]
        x = 0
        while x < n:
            if row[x] == 0:
                x0 = x
                while x < n and row[x] == 0:
                    x += 1
                dark_paths.append(f"M{x0},{y}h{x - x0}v1h-{x - x0}z")
            else:
                x += 1
    path_d = "".join(dark_paths)
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {n} {n}" '
        f'width="{size_px}" height="{size_px}" shape-rendering="crispEdges">'
        f'<rect width="{n}" height="{n}" fill="#ffffff"/>'
        f'<path d="{path_d}" fill="#0a0d12"/>'
        f"</svg>"
    )


def enable_windows_ansi() -> None:
    """Enable ANSI/VT100 escape sequences in Windows terminals when attached to a console."""
    if sys.platform != "win32":
        return
    try:
        kernel32 = ctypes.windll.kernel32
        for handle_id in (-11, -12):  # STD_OUTPUT_HANDLE, STD_ERROR_HANDLE
            handle = kernel32.GetStdHandle(handle_id)
            if handle in (0, -1):
                continue
            mode = ctypes.c_uint32()
            if kernel32.GetConsoleMode(handle, ctypes.byref(mode)):
                kernel32.SetConsoleMode(handle, mode.value | 0x0004)
    except Exception:
        pass


def qr_to_terminal_ascii(text: str, quiet_zone: int = 1, use_ansi: bool = True) -> str:
    """Render compact terminal QR code using Unicode half-blocks and optional ANSI cell colors."""
    mat = generate_qr_matrix(text, quiet_zone=quiet_zone)
    h, w = mat.shape
    lines: list[str] = []
    for y in range(0, h, 2):
        row_parts: list[str] = []
        cur_style = ""
        for x in range(w):
            top_dark = bool(mat[y, x] < 128)
            bot_dark = bool(mat[y + 1, x] < 128) if (y + 1 < h) else False
            if use_ansi:
                if top_dark and bot_dark:
                    style, ch = "\x1b[40m", " "
                elif not top_dark and not bot_dark:
                    style, ch = "\x1b[107m", " "
                elif top_dark and not bot_dark:
                    style, ch = "\x1b[30;107m", "▀"
                else:
                    style, ch = "\x1b[30;107m", "▄"
                if style != cur_style:
                    row_parts.append(style)
                    cur_style = style
                row_parts.append(ch)
            else:
                if top_dark and bot_dark:
                    row_parts.append("█")
                elif top_dark and not bot_dark:
                    row_parts.append("▀")
                elif not top_dark and bot_dark:
                    row_parts.append("▄")
                else:
                    row_parts.append(" ")
        if use_ansi:
            row_parts.append("\x1b[0m")
        lines.append("".join(row_parts))
    return "\n".join(lines)


def _find_adb_executable() -> str | None:
    adb = shutil.which("adb")
    if adb:
        return adb
    local_app_data = os.environ.get("LOCALAPPDATA", "")
    candidates = [
        Path(local_app_data) / "Android" / "Sdk" / "platform-tools" / "adb.exe",
    ]
    for p in candidates:
        if p.exists():
            return str(p)
    return None


def get_adb_status() -> dict[str, object]:
    """Check whether adb is installed and list connected Android devices."""
    adb = _find_adb_executable()
    if not adb:
        return {"available": False, "devices": [], "error": "adb not found in PATH"}
    try:
        proc = subprocess.run(
            [adb, "devices", "-l"],
            capture_output=True,
            text=True,
            timeout=4,
            check=False,
        )
        devices: list[dict[str, str]] = []
        for line in proc.stdout.splitlines()[1:]:
            line = line.strip()
            if not line:
                continue
            parts = line.split()
            if len(parts) >= 2:
                devices.append({"serial": parts[0], "state": parts[1], "detail": " ".join(parts[2:])})
        ready = [d for d in devices if d["state"] == "device"]
        return {
            "available": True,
            "adb_path": adb,
            "devices": devices,
            "connected_count": len(ready),
        }
    except Exception as exc:
        return {"available": True, "devices": [], "connected_count": 0, "error": str(exc)}


def setup_adb_reverse(port: int = 8080) -> dict[str, object]:
    """Run `adb reverse tcp:<port> tcp:<port>` so USB-plugged Android can open http://localhost:<port>/capture."""
    adb = _find_adb_executable()
    if not adb:
        return {"ok": False, "error": "adb executable not found."}
    status = get_adb_status()
    ready = [d for d in status.get("devices", []) if isinstance(d, dict) and d.get("state") == "device"]
    if not ready:
        return {
            "ok": False,
            "error": "No authorized Android device detected via USB. Enable USB Debugging and connect cable.",
            "devices": status.get("devices", []),
        }
    try:
        proc = subprocess.run(
            [adb, "reverse", f"tcp:{port}", f"tcp:{port}"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if proc.returncode != 0:
            return {"ok": False, "error": proc.stderr.strip() or proc.stdout.strip() or "adb reverse failed"}
        return {
            "ok": True,
            "port": port,
            "capture_url": f"http://localhost:{port}/capture",
            "devices": ready,
        }
    except Exception as exc:
        return {"ok": False, "error": str(exc)}
