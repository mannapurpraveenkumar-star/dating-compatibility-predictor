"""Step 1: check an uploaded photo and open it.

Every upload is checked before it is decoded, so a bad file gets a clear
message instead of crashing the app:

* the real format is read from the file's first bytes (never trust the filename);
* width and height are read from the file header, so a tiny file that would
  open into an enormous image ("decompression bomb") is refused early;
* the photo is decoded in memory (never written to disk) and, if it is very
  large, scaled down to WORKING_MAX_SIDE.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass

import cv2
import numpy as np

from app import config


# ---------------------------------------------------------------------------
# Errors
# ---------------------------------------------------------------------------
class VisionError(Exception):
    """Base error with an HTTP status and a stable machine-readable code."""

    status_code = 400
    code = "vision_error"

    def __init__(self, message: str, *, code: str | None = None, status_code: int | None = None):
        super().__init__(message)
        self.message = message
        if code:
            self.code = code
        if status_code:
            self.status_code = status_code


class ImageValidationError(VisionError):
    status_code = 422
    code = "invalid_image"


class DetectorUnavailableError(VisionError):
    status_code = 503
    code = "detector_unavailable"


class DetectionError(VisionError):
    status_code = 500
    code = "detection_failed"


# ---------------------------------------------------------------------------
# Format sniffing and header dimension parsing
# ---------------------------------------------------------------------------
def sniff_format(data: bytes) -> str | None:
    """Identify the format from magic bytes (never trust the filename)."""
    if data[:3] == b"\xff\xd8\xff":
        return "jpeg"
    if data[:8] == b"\x89PNG\r\n\x1a\n":
        return "png"
    if len(data) >= 12 and data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "webp"
    return None


def describe_unsupported(data: bytes) -> str:
    """Give a friendlier name for common formats we do not accept."""
    if data[:6] in (b"GIF87a", b"GIF89a"):
        return "GIF"
    if data[:2] == b"BM":
        return "BMP"
    if data[4:12] in (b"ftypheic", b"ftypheix", b"ftypmif1", b"ftypavif"):
        return "HEIC/AVIF"
    if data[:4] in (b"II*\x00", b"MM\x00*"):
        return "TIFF"
    if data[:5] == b"%PDF-":
        return "PDF"
    return "an unrecognised format"


def _png_size(data: bytes) -> tuple[int, int] | None:
    if len(data) < 24 or data[12:16] != b"IHDR":
        return None
    w, h = struct.unpack(">II", data[16:24])
    return w, h


def _jpeg_size(data: bytes) -> tuple[int, int] | None:
    i, n = 2, len(data)
    sof = {0xC0, 0xC1, 0xC2, 0xC3, 0xC5, 0xC6, 0xC7, 0xC9, 0xCA, 0xCB, 0xCD, 0xCE, 0xCF}
    while i + 4 <= n:
        if data[i] != 0xFF:
            i += 1
            continue
        marker = data[i + 1]
        if marker == 0xFF:            # fill byte
            i += 1
            continue
        if marker in (0xD8, 0x01) or 0xD0 <= marker <= 0xD7:
            i += 2
            continue
        if i + 4 > n:
            return None
        seg_len = struct.unpack(">H", data[i + 2 : i + 4])[0]
        if marker in sof:
            if i + 9 > n:
                return None
            h, w = struct.unpack(">HH", data[i + 5 : i + 9])
            return w, h
        if seg_len < 2:
            return None
        i += 2 + seg_len
    return None


def _webp_size(data: bytes) -> tuple[int, int] | None:
    if len(data) < 30:
        return None
    chunk = data[12:16]
    if chunk == b"VP8X":
        w = 1 + int.from_bytes(data[24:27], "little")
        h = 1 + int.from_bytes(data[27:30], "little")
        return w, h
    if chunk == b"VP8 ":
        w, h = struct.unpack("<HH", data[26:30])
        return w & 0x3FFF, h & 0x3FFF
    if chunk == b"VP8L":
        b = data[21:25]
        bits = int.from_bytes(b, "little")
        return (bits & 0x3FFF) + 1, ((bits >> 14) & 0x3FFF) + 1
    return None


def header_dimensions(data: bytes, fmt: str) -> tuple[int, int] | None:
    """Read width/height from the file header *before* decoding.

    This blocks "decompression bombs" (tiny files that decode to enormous
    images) without spending memory on a full decode.
    """
    try:
        return {"png": _png_size, "jpeg": _jpeg_size, "webp": _webp_size}[fmt](data)
    except (struct.error, KeyError, IndexError):
        return None


# ---------------------------------------------------------------------------
# Decoding
# ---------------------------------------------------------------------------
@dataclass
class DecodedImage:
    image: np.ndarray          # BGR, uint8, H x W x 3
    fmt: str
    width: int
    height: int
    byte_size: int


def decode_image(data: bytes) -> DecodedImage:
    """Validate and decode upload bytes into a BGR image held in memory."""
    if not data:
        raise ImageValidationError("The uploaded file is empty.", code="empty_file", status_code=400)

    if len(data) > config.MAX_UPLOAD_BYTES:
        mb = config.MAX_UPLOAD_BYTES / (1024 * 1024)
        raise ImageValidationError(
            f"The file is larger than the {mb:.0f} MB limit.", code="file_too_large", status_code=413
        )

    fmt = sniff_format(data)
    if fmt is None:
        raise ImageValidationError(
            f"Unsupported file type ({describe_unsupported(data)}). Please upload a JPEG, PNG or WebP photo.",
            code="unsupported_format",
            status_code=415,
        )

    dims = header_dimensions(data, fmt)
    if dims is not None:
        w, h = dims
        if w * h > config.MAX_IMAGE_PIXELS:
            raise ImageValidationError(
                f"The image is {w} x {h} pixels, which exceeds the "
                f"{config.MAX_IMAGE_PIXELS / 1e6:.0f}-megapixel limit.",
                code="too_many_pixels",
                status_code=413,
            )

    buf = np.frombuffer(data, dtype=np.uint8)
    try:
        # IMREAD_COLOR applies EXIF orientation, so phone photos appear upright.
        image = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    except cv2.error:
        image = None
    if image is None or image.size == 0:
        raise ImageValidationError(
            "The file could not be read as an image. It may be corrupted or incomplete.",
            code="corrupted_image",
        )

    h, w = image.shape[:2]
    if w * h > config.MAX_IMAGE_PIXELS:
        raise ImageValidationError(
            f"The image is {w} x {h} pixels, which exceeds the "
            f"{config.MAX_IMAGE_PIXELS / 1e6:.0f}-megapixel limit.",
            code="too_many_pixels",
            status_code=413,
        )
    if min(w, h) < config.MIN_IMAGE_SIDE:
        raise ImageValidationError(
            f"The image is only {w} x {h} pixels. Please use a photo at least "
            f"{config.MIN_IMAGE_SIDE} pixels on each side.",
            code="image_too_small",
        )
    # Work on a copy no larger than WORKING_MAX_SIDE: keeps memory low on small
    # servers (several photos at once) without losing useful face detail.
    s = config.WORKING_MAX_SIDE / max(w, h)
    if s < 1:
        image = cv2.resize(image, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)
    return DecodedImage(image=image, fmt=fmt, width=w, height=h, byte_size=len(data))
