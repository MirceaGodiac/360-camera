"""Google Photo Sphere GPano XMP metadata injection & parsing for equirectangular JPEGs."""

from __future__ import annotations

import re
import struct

XMP_HEADER = b"http://ns.adobe.com/xap/1.0/\x00"


def build_gpano_xmp(
    width: int,
    height: int,
    heading_deg: float = 0.0,
    cropped_top: int = 0,
    cropped_height: int | None = None,
    software: str = "SphereSpin 360",
) -> str:
    """Create valid Adobe XMP RDF packet with Google GPano equirectangular tags."""
    ch = cropped_height if cropped_height is not None else height
    heading = round(float(heading_deg) % 360.0, 2)
    return (
        '<?xpacket begin="\ufeff" id="W5M0MpCehiHzreSzNTczkc9d"?>'
        '<x:xmpmeta xmlns:x="adobe:ns:meta/">'
        '<rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">'
        '<rdf:Description rdf:about="" '
        'xmlns:GPano="http://ns.google.com/photos/1.0/panorama/" '
        'xmlns:xmp="http://ns.adobe.com/xap/1.0/">'
        f"<xmp:CreatorTool>{software}</xmp:CreatorTool>"
        "<GPano:UsePanoramaViewer>True</GPano:UsePanoramaViewer>"
        "<GPano:CaptureSoftware>SphereSpin 360</GPano:CaptureSoftware>"
        "<GPano:StitchingSoftware>SphereSpin 360 (OpenCV + SciPy)</GPano:StitchingSoftware>"
        "<GPano:ProjectionType>equirectangular</GPano:ProjectionType>"
        f"<GPano:PoseHeadingDegrees>{heading}</GPano:PoseHeadingDegrees>"
        "<GPano:InitialViewHeadingDegrees>0</GPano:InitialViewHeadingDegrees>"
        "<GPano:InitialViewPitchDegrees>0</GPano:InitialViewPitchDegrees>"
        "<GPano:InitialViewRollDegrees>0</GPano:InitialViewRollDegrees>"
        f"<GPano:FullPanoWidthPixels>{int(width)}</GPano:FullPanoWidthPixels>"
        f"<GPano:FullPanoHeightPixels>{int(height)}</GPano:FullPanoHeightPixels>"
        f"<GPano:CroppedAreaImageWidthPixels>{int(width)}</GPano:CroppedAreaImageWidthPixels>"
        f"<GPano:CroppedAreaImageHeightPixels>{int(ch)}</GPano:CroppedAreaImageHeightPixels>"
        "<GPano:CroppedAreaLeftPixels>0</GPano:CroppedAreaLeftPixels>"
        f"<GPano:CroppedAreaTopPixels>{int(cropped_top)}</GPano:CroppedAreaTopPixels>"
        "</rdf:Description>"
        "</rdf:RDF>"
        "</x:xmpmeta>"
        '<?xpacket end="w"?>'
    )


def inject_gpano_xmp(
    jpeg_bytes: bytes,
    width: int,
    height: int,
    heading_deg: float = 0.0,
    cropped_top: int = 0,
    cropped_height: int | None = None,
) -> bytes:
    """Insert an APP1 GPano XMP segment right after the JPEG SOI (0xFFD8) marker."""
    if not jpeg_bytes.startswith(b"\xff\xd8"):
        raise ValueError("Input bytes are not a valid JPEG (missing SOI marker)")

    xmp_xml = build_gpano_xmp(
        width=width,
        height=height,
        heading_deg=heading_deg,
        cropped_top=cropped_top,
        cropped_height=cropped_height,
    ).encode("utf-8")
    payload = XMP_HEADER + xmp_xml
    seg_len = len(payload) + 2
    if seg_len >= 65535:
        raise ValueError("XMP payload exceeds JPEG APP1 64KB limit")

    app1_segment = b"\xff\xe1" + struct.pack(">H", seg_len) + payload
    return jpeg_bytes[:2] + app1_segment + jpeg_bytes[2:]


def read_gpano_xmp(jpeg_bytes: bytes) -> dict[str, str | int | float | bool] | None:
    """Parse GPano XMP tags from a JPEG byte stream (returns None if absent)."""
    if not jpeg_bytes.startswith(b"\xff\xd8"):
        return None
    pos = 2
    n = len(jpeg_bytes)
    while pos + 4 <= n:
        if jpeg_bytes[pos] != 0xFF:
            break
        marker = jpeg_bytes[pos + 1]
        if marker in (0xDA, 0xD9):  # SOS / EOI
            break
        if marker == 0x00 or (0xD0 <= marker <= 0xD8):
            pos += 2
            continue
        seg_len = struct.unpack(">H", jpeg_bytes[pos + 2 : pos + 4])[0]
        seg_data = jpeg_bytes[pos + 4 : pos + 2 + seg_len]
        if marker == 0xE1 and seg_data.startswith(XMP_HEADER):
            xml_text = seg_data[len(XMP_HEADER) :].decode("utf-8", errors="replace")
            tags: dict[str, str | int | float | bool] = {}
            for m in re.finditer(r"<GPano:([A-Za-z0-9_]+)>([^<]*)</GPano:\1>", xml_text):
                k, v = m.group(1), m.group(2).strip()
                if v in ("True", "False"):
                    tags[k] = v == "True"
                elif re.fullmatch(r"-?\d+", v):
                    tags[k] = int(v)
                elif re.fullmatch(r"-?\d+\.\d+", v):
                    tags[k] = float(v)
                else:
                    tags[k] = v
            return tags
        pos += 2 + seg_len
    return None
