"""Secure, local-only image processor for Tom / OpenJarvis vision capabilities.

Enforces:
1. Strict magic-byte format sniffing (PNG, JPEG, WebP, GIF) ignoring file extension.
2. Verification that Pillow decoded image format strictly agrees with magic-byte format.
3. 10 MB raw input size limit.
4. 16 megapixel (16,000,000 pixels) decoded image limit checked before raster decompression.
5. Scoped Pillow DecompressionBombWarning escalation to error without altering global warning state.
6. Processing frame 0 of animated images without scanning or enumerating all animation frames.
7. Aspect-ratio preserving downsampling to a maximum bounding box of 1024 x 1024.
8. Predictable output policy (RGB mode; transparent inputs composited onto solid white; output format JPEG or PNG).
9. Strict 1 MB (1,048,576 bytes) limit on binary encoded image bytes with bounded adaptive compression.
10. Exception-safe release of all temporary buffers, conversion images, and file handles.
"""

from __future__ import annotations

import base64
import io
import logging
import os
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO, Optional, Union

try:
    from PIL import Image
except ImportError:  # pragma: no cover - optional runtime dependency
    Image = None  # type: ignore[assignment]

logger = logging.getLogger(__name__)

# Constants and limits
MAX_RAW_INPUT_BYTES = 10 * 1024 * 1024  # 10 MB raw input limit
MAX_DECODED_PIXELS = 16_000_000  # 16 Megapixels limit
MAX_DIMENSION = 1024  # Max width or height for model input bounding box
MAX_ENCODED_IMAGE_BYTES = 1 * 1024 * 1024  # 1 MB binary encoded image limit
MAX_ENCODED_PAYLOAD_BYTES = MAX_ENCODED_IMAGE_BYTES  # Backward-compatible alias

# Magic byte signatures
MAGIC_PNG = b"\x89PNG\r\n\x1a\n"
MAGIC_JPEG = b"\xff\xd8\xff"
MAGIC_GIF87A = b"GIF87a"
MAGIC_GIF89A = b"GIF89a"
MAGIC_RIFF = b"RIFF"
MAGIC_WEBP = b"WEBP"

SUPPORTED_FORMATS = ("PNG", "JPEG", "WEBP", "GIF")
ACCEPTED_PREFERRED_FORMATS = ("JPEG", "PNG")


class VisionError(Exception):
    """Base exception for vision processing errors."""


class ImageValidationError(VisionError, ValueError):
    """Raised when input image data is invalid, malformed, or exceeds raw limits."""


class UnsupportedImageFormatError(ImageValidationError):
    """Raised when image format is unsupported or magic bytes are missing/invalid."""


class DecompressionBombError(ImageValidationError):
    """Raised when image exceeds the maximum decoded pixel limit (16 MP)."""


class ImageProcessingError(VisionError):
    """Raised when image cannot be decoded, resized, or compressed under limits."""


@dataclass(slots=True, frozen=True)
class ProcessedImage:
    """Result of safe image processing.

    Attributes:
        base64_data: Base64-encoded ASCII representation of the processed image.
        format: Output encoding format ('JPEG' or 'PNG').
        width: Output image width in pixels (clamped to max_dimension).
        height: Output image height in pixels (clamped to max_dimension).
        original_format: Detected format of raw input ('PNG', 'JPEG', 'WEBP', 'GIF').
        original_width: Width of the original raw image before downsampling.
        original_height: Height of the original raw image before downsampling.
        size_bytes: Size of the binary encoded image in bytes (enforced <= 1 MB).
        mime_type: MIME type of the encoded image (e.g. 'image/jpeg' or 'image/png').
    """

    base64_data: str
    format: str
    width: int
    height: int
    original_format: str
    original_width: int
    original_height: int
    size_bytes: int
    mime_type: str

    def to_dict(self) -> dict[str, Union[str, int]]:
        return {
            "format": self.format,
            "width": self.width,
            "height": self.height,
            "original_format": self.original_format,
            "original_width": self.original_width,
            "original_height": self.original_height,
            "size_bytes": self.size_bytes,
            "mime_type": self.mime_type,
        }


def detect_image_format(data: bytes) -> str:
    """Detect image format strictly from header magic bytes.

    Returns:
        One of 'PNG', 'JPEG', 'WEBP', 'GIF'.

    Raises:
        UnsupportedImageFormatError: If magic bytes do not match supported formats.
    """
    if len(data) < 12:
        raise UnsupportedImageFormatError(
            f"Image data too short ({len(data)} bytes) to verify format headers."
        )

    if data.startswith(MAGIC_PNG):
        return "PNG"
    if data.startswith(MAGIC_JPEG):
        return "JPEG"
    if data.startswith(MAGIC_GIF87A) or data.startswith(MAGIC_GIF89A):
        return "GIF"
    if data.startswith(MAGIC_RIFF) and data[8:12] == MAGIC_WEBP:
        return "WEBP"

    raise UnsupportedImageFormatError(
        "Unsupported or unrecognized image format. Only PNG, JPEG, WebP, and GIF are permitted."
    )


class ImageProcessor:
    """Safe, sandboxed image processor for local vision inference."""

    def __init__(
        self,
        max_dimension: int = MAX_DIMENSION,
        max_raw_bytes: int = MAX_RAW_INPUT_BYTES,
        max_pixels: int = MAX_DECODED_PIXELS,
        max_payload_bytes: int = MAX_ENCODED_IMAGE_BYTES,
    ) -> None:
        if (
            not isinstance(max_payload_bytes, int)
            or isinstance(max_payload_bytes, bool)
            or max_payload_bytes <= 0
        ):
            raise ImageValidationError(
                f"max_payload_bytes must be a positive integer, got {max_payload_bytes!r}."
            )
        if max_payload_bytes > MAX_ENCODED_IMAGE_BYTES:
            raise ImageValidationError(
                f"max_payload_bytes ({max_payload_bytes} bytes) cannot exceed the hard limit "
                f"of MAX_ENCODED_IMAGE_BYTES ({MAX_ENCODED_IMAGE_BYTES} bytes / 1 MB)."
            )

        self.max_dimension = max_dimension
        self.max_raw_bytes = max_raw_bytes
        self.max_pixels = max_pixels
        self.max_payload_bytes = max_payload_bytes

    def _read_input_bytes(
        self,
        image_input: Union[bytes, bytearray, BinaryIO, str, Path],
    ) -> bytes:
        """Read and validate raw input bytes within size bounds."""
        if image_input is None:
            raise ImageValidationError("Image input cannot be None.")

        data: bytes
        if isinstance(image_input, (str, Path)):
            path = Path(image_input)
            if not path.is_file():
                raise ImageValidationError(
                    f"Image file does not exist or is not a file: {path}"
                )
            try:
                stat = path.stat()
                if stat.st_size == 0:
                    raise ImageValidationError(f"Image file is empty (0 bytes): {path}")
                if stat.st_size > self.max_raw_bytes:
                    raise ImageValidationError(
                        f"Image file exceeds maximum allowed size ({stat.st_size} > {self.max_raw_bytes} bytes): {path}"
                    )
                with open(path, "rb") as f:
                    data = f.read(self.max_raw_bytes + 1)
            except OSError as exc:
                raise ImageValidationError(
                    f"Failed to read image file '{path}': {exc}"
                ) from exc
        elif isinstance(image_input, (bytes, bytearray)):
            data = bytes(image_input)
        elif hasattr(image_input, "read"):
            try:
                data = image_input.read(self.max_raw_bytes + 1)
            except (ValueError, OSError) as exc:
                raise ImageValidationError(
                    f"Failed to read from image stream: {exc}"
                ) from exc
        else:
            raise ImageValidationError(
                f"Unsupported image input type: {type(image_input).__name__}"
            )

        if not data:
            raise ImageValidationError("Image input data is empty.")

        if len(data) > self.max_raw_bytes:
            raise ImageValidationError(
                f"Image input exceeds maximum allowed size ({len(data)} > {self.max_raw_bytes} bytes)."
            )

        return data

    def process(
        self,
        image_input: Union[bytes, bytearray, BinaryIO, str, Path],
        preferred_format: str = "JPEG",
    ) -> ProcessedImage:
        """Process an image into a validated, bounded, base64-encoded visual payload.

        Args:
            image_input: Raw image bytes, file stream, or file path.
            preferred_format: Target encoding format ('JPEG' or 'PNG'). Defaults to 'JPEG'.

        Returns:
            ProcessedImage instance containing normalized base64 payload and metadata.

        Raises:
            ImageValidationError: If input is empty, truncated, malformed, or exceeds raw limits.
            UnsupportedImageFormatError: If image format is unsupported.
            DecompressionBombError: If image exceeds 16 MP decoded size.
            ImageProcessingError: If decoding or compression fails.
        """
        # 1. Validate preferred_format strictly (accept only JPEG and PNG)
        if not isinstance(preferred_format, str):
            raise ImageValidationError(
                f"preferred_format must be a string, got {type(preferred_format).__name__}"
            )
        target_format = preferred_format.strip().upper()
        if target_format not in ACCEPTED_PREFERRED_FORMATS:
            raise ImageValidationError(
                f"Unsupported preferred_format '{preferred_format}'. Only 'JPEG' and 'PNG' are accepted."
            )

        # 2. Read and validate raw input size
        raw_bytes = self._read_input_bytes(image_input)

        # 3. Content-based magic byte format sniffing (rejects file extension deception)
        detected_format = detect_image_format(raw_bytes)

        # 4. Scoped Pillow opening with warning escalation
        # We enforce decompression-bomb protection locally without altering global warning filters.
        # Note: Pillow's DecompressionBombWarning is escalated via simplefilter.
        # Pillow's DecompressionBombError is an Exception, caught directly in except.
        stream = io.BytesIO(raw_bytes)
        if Image is None:
            raise ImageProcessingError(
                "Pillow is required for image processing. Install it with: uv pip install pillow"
            )
        img: Optional[Image.Image] = None
        processed_img: Optional[Image.Image] = None

        try:
            with warnings.catch_warnings():
                warnings.simplefilter("error", Image.DecompressionBombWarning)
                try:
                    img = Image.open(stream)
                except (
                    Image.DecompressionBombWarning,
                    Image.DecompressionBombError,
                ) as err:
                    raise DecompressionBombError(
                        f"Decompression bomb rejected: {err}"
                    ) from err
                except Exception as exc:
                    raise ImageValidationError(
                        f"Failed to decode image header: {exc}"
                    ) from exc

            # 5. Verify Pillow decoded format agrees with magic-byte format
            if not img.format or img.format.upper() != detected_format:
                raise ImageValidationError(
                    f"Format mismatch: magic bytes indicate '{detected_format}', "
                    f"but decoded image format is '{img.format}'."
                )

            # 6. Process frame zero without scanning or enumerating all animation frames
            if hasattr(img, "seek"):
                try:
                    img.seek(0)
                except (EOFError, OSError):
                    pass

            orig_w, orig_h = img.size
            orig_format = img.format.upper()

            # 7. Verify pixel count before full raster decompression
            pixel_count = orig_w * orig_h
            if pixel_count > self.max_pixels:
                raise DecompressionBombError(
                    f"Image decoded size {orig_w}x{orig_h} ({pixel_count} pixels) "
                    f"exceeds maximum allowed limit of {self.max_pixels} pixels (16 MP)."
                )

            # 8. Dimension calculation preserving aspect ratio
            target_w, target_h = orig_w, orig_h
            if orig_w > self.max_dimension or orig_h > self.max_dimension:
                scale = min(self.max_dimension / orig_w, self.max_dimension / orig_h)
                target_w = max(1, int(round(orig_w * scale)))
                target_h = max(1, int(round(orig_h * scale)))

            # 9. Exception-safe raster decoding and compositing
            # Transparent inputs are composited onto solid white background in RGB mode
            if img.mode in ("RGBA", "LA") or (
                img.mode == "P" and "transparency" in img.info
            ):
                rgba: Optional[Image.Image] = None
                alpha: Optional[Image.Image] = None
                background: Optional[Image.Image] = None
                try:
                    rgba = img.convert("RGBA")
                    alpha = rgba.getchannel("A")
                    background = Image.new("RGB", rgba.size, (255, 255, 255))
                    background.paste(rgba, mask=alpha)
                    processed_img = background
                    background = None  # Transferred ownership to processed_img
                finally:
                    if alpha is not None:
                        alpha.close()
                    if rgba is not None:
                        rgba.close()
                    if background is not None:
                        background.close()
            elif img.mode != "RGB":
                processed_img = img.convert("RGB")
            else:
                processed_img = img.copy()

            # 10. Exception-safe resizing
            if (target_w, target_h) != (orig_w, orig_h):
                resized: Optional[Image.Image] = None
                try:
                    resized = processed_img.resize(
                        (target_w, target_h), Image.Resampling.LANCZOS
                    )
                    processed_img.close()
                    processed_img = resized
                    resized = None  # Transferred ownership
                finally:
                    if resized is not None:
                        resized.close()

            # 11. Bounded encoding & binary payload size enforcement (<= max_payload_bytes)
            encoded_bytes, out_format, mime_type = self._encode_bounded(
                processed_img,
                preferred_format=target_format,
            )

        finally:
            if img is not None:
                img.close()
            if processed_img is not None:
                processed_img.close()
            stream.close()

        b64_str = base64.b64encode(encoded_bytes).decode("ascii")

        return ProcessedImage(
            base64_data=b64_str,
            format=out_format,
            width=target_w,
            height=target_h,
            original_format=orig_format,
            original_width=orig_w,
            original_height=orig_h,
            size_bytes=len(encoded_bytes),
            mime_type=mime_type,
        )

    def _encode_bounded(
        self,
        img: Image.Image,
        preferred_format: str,
    ) -> tuple[bytes, str, str]:
        """Encode image ensuring the binary output does not exceed max_payload_bytes.

        Applies bounded adaptive compression if output initially exceeds the limit.
        Never silently exceeds max_payload_bytes.

        Args:
            img: PIL Image to encode.
            preferred_format: Target format ('JPEG' or 'PNG').

        Returns:
            Tuple of (binary_encoded_bytes, out_format, mime_type).

        Raises:
            ImageProcessingError: If image cannot be compressed below max_payload_bytes.
        """
        current_img = img

        # 1. When the preferred format is PNG, encode PNG exactly once
        if preferred_format == "PNG":
            buf = io.BytesIO()
            try:
                current_img.save(buf, format="PNG", optimize=True)
                data = buf.getvalue()
            finally:
                buf.close()

            if len(data) <= self.max_payload_bytes:
                return data, "PNG", "image/png"

            logger.debug(
                "PNG encoding (%d bytes) exceeded limit of %d bytes; falling back to JPEG compression.",
                len(data),
                self.max_payload_bytes,
            )

        # 2. JPEG compression loop: start at quality 85, then try 70, 55, and 40
        quality_steps = [85, 70, 55, 40]
        data = b""
        for q in quality_steps:
            buf = io.BytesIO()
            try:
                current_img.save(buf, format="JPEG", quality=q, optimize=True)
                data = buf.getvalue()
            finally:
                buf.close()

            if len(data) <= self.max_payload_bytes:
                return data, "JPEG", "image/jpeg"

        # 3. Bounded spatial downscaling fallback (0.75x, 0.5x at quality 50)
        for scale_factor in [0.75, 0.5]:
            w = max(1, int(current_img.width * scale_factor))
            h = max(1, int(current_img.height * scale_factor))
            scaled: Optional[Image.Image] = None
            buf = io.BytesIO()
            try:
                scaled = current_img.resize((w, h), Image.Resampling.LANCZOS)
                scaled.save(buf, format="JPEG", quality=50, optimize=True)
                data = buf.getvalue()
            finally:
                buf.close()
                if scaled is not None:
                    scaled.close()

            if len(data) <= self.max_payload_bytes:
                return data, "JPEG", "image/jpeg"

        raise ImageProcessingError(
            f"Encoded binary image size ({len(data)} bytes) exceeds maximum limit of "
            f"{self.max_payload_bytes} bytes (1 MB) even after bounded adaptive compression."
        )


__all__ = [
    "ACCEPTED_PREFERRED_FORMATS",
    "DecompressionBombError",
    "ImageProcessingError",
    "ImageProcessor",
    "ImageValidationError",
    "MAX_DECODED_PIXELS",
    "MAX_DIMENSION",
    "MAX_ENCODED_IMAGE_BYTES",
    "MAX_ENCODED_PAYLOAD_BYTES",
    "MAX_RAW_INPUT_BYTES",
    "ProcessedImage",
    "SUPPORTED_FORMATS",
    "UnsupportedImageFormatError",
    "VisionError",
    "detect_image_format",
]
