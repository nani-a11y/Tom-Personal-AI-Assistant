"""Optional, local-only document image OCR for Tom / OpenJarvis.

Design invariants:
- Local processing only (optional ``pytesseract`` + local ``tesseract`` binary).
- Never falls back to a remote/cloud OCR service.
- Validates image inputs through ``SafeImageFileInterface`` and ``ImageProcessor``
  (magic bytes, size limit, pixel limit, scoped decompression-bomb escalation,
  symlinks/traversal rejection, animated frame 0 only).
- Treats all extracted text as untrusted data: applies fail-closed
  ``BoundaryGuard(mode="redact", require_scanners=True)``, ``CredentialStripper``,
  local path masking, and ``<untrusted_content source="tom_vision_ocr" type="ocr">``
  framing.
- Redacts extracted text from ``__repr__`` / ``__str__`` and logs.
"""

from __future__ import annotations

import abc
import io
import logging
import re
import shutil
import time
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Tuple, Union

try:
    from PIL import Image, ImageOps
except ImportError:  # pragma: no cover - optional runtime dependency
    Image = None  # type: ignore[assignment]
    ImageOps = None  # type: ignore[assignment]

from openjarvis.security.boundary import BoundaryGuard
from openjarvis.security.credential_stripper import CredentialStripper
from openjarvis.security.prompt_guard import wrap_untrusted_content
from openjarvis.speech.interruption import CancellationToken
from openjarvis.vision.file_interface import SafeImageFileInterface
from openjarvis.vision.processor import (
    MAX_DECODED_PIXELS,
    MAX_RAW_INPUT_BYTES,
    ImageProcessor,
    ImageValidationError,
    VisionError,
    detect_image_format,
)

logger = logging.getLogger(__name__)

_SAFE_LANG_RE = re.compile(
    r"^[a-z]{3}(?:_[a-zA-Z]{2,8})?(?:\+[a-z]{3}(?:_[a-zA-Z]{2,8})?)*$"
)
_USER_HOME_PATH_RE = re.compile(r"(?:/home/[^/\s'\"]+|/Users/[^/\s'\"]+)")
MAX_OCR_TEXT_CHARS = 100_000


class OCRError(VisionError):
    """Base exception for local OCR operations."""


class OCRBackendUnavailableError(OCRError):
    """Raised when no local OCR engine is installed or available."""


class OCRTimeoutError(OCRError):
    """Raised when local OCR execution exceeds its timeout budget."""


def _mask_paths(text: str) -> str:
    return _USER_HOME_PATH_RE.sub("~", text)


@dataclass(frozen=True, slots=True)
class OCRResult:
    """Structured result of local document OCR extraction.

    Extracted text is redacted in ``__repr__`` and ``__str__`` to prevent
    accidental sensitive text leakage in logs or tracebacks.
    """

    text: str
    untrusted_content: str
    backend: str
    language: str
    original_format: str
    width: int
    height: int
    duration_ms: int
    truncated: bool = False
    warnings: Tuple[str, ...] = field(default_factory=tuple)

    def __repr__(self) -> str:
        return (
            f"<OCRResult backend={self.backend!r} lang={self.language!r} "
            f"format={self.original_format!r} dims=({self.width}, {self.height}) "
            f"chars={len(self.text)} truncated={self.truncated} "
            f"duration_ms={self.duration_ms}>"
        )

    def __str__(self) -> str:
        return self.__repr__()

    def to_dict(self) -> dict[str, object]:
        return {
            "text": self.text,
            "untrusted_content": self.untrusted_content,
            "backend": self.backend,
            "language": self.language,
            "original_format": self.original_format,
            "width": self.width,
            "height": self.height,
            "duration_ms": self.duration_ms,
            "truncated": self.truncated,
            "warnings": list(self.warnings),
        }


class OCRBackend(abc.ABC):
    """Abstract interface for local OCR engines."""

    @property
    @abc.abstractmethod
    def name(self) -> str:
        """Short backend identifier."""

    @abc.abstractmethod
    def is_available(self) -> bool:
        """Return True iff the local OCR backend can execute offline."""

    @abc.abstractmethod
    def extract(
        self,
        image: Image.Image,
        *,
        language: str = "eng",
        timeout: float = 30.0,
    ) -> str:
        """Extract text from an already-validated, transposed Pillow Image."""


class TesseractOCRBackend(OCRBackend):
    """Optional local OCR backend backed by ``pytesseract`` + ``tesseract``."""

    def __init__(self, tesseract_cmd: Optional[str] = None) -> None:
        self._tesseract_cmd = tesseract_cmd

    @property
    def name(self) -> str:
        return "tesseract"

    def _resolve_binary(self) -> Optional[str]:
        if self._tesseract_cmd:
            return self._tesseract_cmd if Path(self._tesseract_cmd).is_file() else None
        return shutil.which("tesseract")

    def is_available(self) -> bool:
        if self._resolve_binary() is None:
            return False
        try:
            import pytesseract  # noqa: F401
        except ImportError:
            return False
        return True

    def extract(
        self,
        image: Image.Image,
        *,
        language: str = "eng",
        timeout: float = 30.0,
    ) -> str:
        binary = self._resolve_binary()
        if binary is None:
            raise OCRBackendUnavailableError(
                "Local Tesseract OCR binary is not installed. "
                "Install the OS package (e.g., 'sudo apt install tesseract-ocr') "
                "and Python wrapper ('pip install pytesseract')."
            )
        try:
            import pytesseract
        except ImportError as exc:
            raise OCRBackendUnavailableError(
                "Optional dependency 'pytesseract' is not installed. "
                "Install with: pip install pytesseract"
            ) from exc

        pytesseract.pytesseract.tesseract_cmd = binary
        try:
            text = pytesseract.image_to_string(
                image,
                lang=language,
                timeout=max(1.0, float(timeout)),
            )
        except RuntimeError as exc:
            if "timeout" in str(exc).lower():
                raise OCRTimeoutError(
                    f"Local OCR timed out after {timeout:.1f}s."
                ) from exc
            raise OCRError("Local OCR extraction failed.") from exc
        except Exception as exc:
            raise OCRError("Local OCR extraction failed.") from exc
        return str(text or "")


class MockOCRBackend(OCRBackend):
    """Deterministic mock OCR backend for unit tests (no system binary required)."""

    def __init__(
        self,
        text: str = "Sample extracted text.",
        *,
        available: bool = True,
        exception_to_raise: Optional[Exception] = None,
    ) -> None:
        self._text = text
        self._available = available
        self._exception_to_raise = exception_to_raise
        self.call_count = 0
        self.last_language: Optional[str] = None
        self.last_size: Optional[Tuple[int, int]] = None

    @property
    def name(self) -> str:
        return "mock_ocr"

    def is_available(self) -> bool:
        return self._available

    def extract(
        self,
        image: Image.Image,
        *,
        language: str = "eng",
        timeout: float = 30.0,
    ) -> str:
        self.call_count += 1
        self.last_language = language
        self.last_size = image.size
        if not self._available:
            raise OCRBackendUnavailableError("Mock OCR backend is unavailable.")
        if self._exception_to_raise is not None:
            raise self._exception_to_raise
        return self._text


def _decode_safe_image_for_ocr(
    raw_bytes: bytes,
    *,
    max_raw_bytes: int = MAX_RAW_INPUT_BYTES,
    max_pixels: int = MAX_DECODED_PIXELS,
) -> Tuple[Image.Image, str, Tuple[str, ...]]:
    """Decode raw image bytes safely for OCR (frame 0 only, EXIF transposed)."""
    if not raw_bytes:
        raise ImageValidationError("Image data is empty.")
    if len(raw_bytes) > max_raw_bytes:
        raise ImageValidationError(
            f"Image exceeds maximum raw input limit ({max_raw_bytes} bytes)."
        )
    magic_fmt = detect_image_format(raw_bytes)
    warnings_out: list[str] = []

    if Image is None or ImageOps is None:
        raise OCRBackendUnavailableError(
            "Pillow is required for OCR image decoding. "
            "Install it with: uv pip install pillow"
        )
    with warnings.catch_warnings():
        warnings.simplefilter("error", Image.DecompressionBombWarning)
        img = Image.open(io.BytesIO(raw_bytes))
        try:
            decoded_fmt = (img.format or "").upper()
            if decoded_fmt != magic_fmt:
                raise ImageValidationError(
                    "Decoded image format does not match magic-byte header."
                )
            w, h = img.size
            if w <= 0 or h <= 0 or (w * h) > max_pixels:
                raise ImageValidationError(
                    f"Image pixel count ({w * h}) exceeds maximum limit ({max_pixels})."
                )
            # For animated images, only inspect frame 0.
            if getattr(img, "is_animated", False):
                img.seek(0)
                warnings_out.append("Animated image: extracted text from frame 0 only.")
            img.load()
            transposed = ImageOps.exif_transpose(img)
            if transposed is not img:
                img.close()
                img = transposed
            if img.mode not in ("RGB", "L"):
                rgb = img.convert("RGB")
                img.close()
                img = rgb
            return img, magic_fmt, tuple(warnings_out)
        except Exception:
            try:
                img.close()
            except Exception:
                pass
            raise


class LocalOCRService:
    """Safe, offline-only document OCR service."""

    def __init__(
        self,
        *,
        backend: Optional[OCRBackend] = None,
        file_interface: Optional[SafeImageFileInterface] = None,
        processor: Optional[ImageProcessor] = None,
        boundary_guard: Optional[BoundaryGuard] = None,
        stripper: Optional[CredentialStripper] = None,
    ) -> None:
        self.backend: OCRBackend = backend or TesseractOCRBackend()
        self.processor = processor or ImageProcessor()
        self.file_interface = file_interface or SafeImageFileInterface(
            processor=self.processor
        )
        self.boundary_guard = (
            boundary_guard
            if boundary_guard is not None
            else BoundaryGuard(mode="redact", enabled=True, require_scanners=True)
        )
        self.stripper = stripper or CredentialStripper()

    def is_available(self) -> bool:
        return self.backend.is_available()

    def extract_text(
        self,
        image_input: Union[str, Path, bytes, bytearray],
        *,
        language: str = "eng",
        timeout: float = 30.0,
        cancellation_token: Optional[CancellationToken] = None,
    ) -> OCRResult:
        """Validate a local image, run offline OCR, and wrap output as untrusted."""
        if cancellation_token:
            cancellation_token.check()

        if not _SAFE_LANG_RE.fullmatch(language):
            raise ImageValidationError(
                f"Invalid OCR language code: {language!r} (expected e.g. 'eng')."
            )

        if not self.backend.is_available():
            raise OCRBackendUnavailableError(
                "Local OCR backend is unavailable. Install 'tesseract-ocr' and "
                "'pytesseract' for offline document text extraction."
            )

        if isinstance(image_input, (str, Path)):
            raw_bytes = self.file_interface.read_workspace_image(
                image_input, cancellation_token=cancellation_token
            )
        elif isinstance(image_input, (bytes, bytearray)):
            raw_bytes = bytes(image_input)
        else:
            raise ImageValidationError(
                f"Unsupported image input type: {type(image_input).__name__}"
            )

        if cancellation_token:
            cancellation_token.check()

        started = time.monotonic()
        img, orig_fmt, decode_warnings = _decode_safe_image_for_ocr(
            raw_bytes,
            max_raw_bytes=self.processor.max_raw_bytes,
            max_pixels=self.processor.max_pixels,
        )
        try:
            width, height = img.size
            if cancellation_token:
                cancellation_token.check()
            raw_text = self.backend.extract(img, language=language, timeout=timeout)
        finally:
            try:
                img.close()
            except Exception:
                pass

        duration_ms = int((time.monotonic() - started) * 1000)
        warnings_list = list(decode_warnings)
        truncated = False
        if len(raw_text) > MAX_OCR_TEXT_CHARS:
            raw_text = raw_text[:MAX_OCR_TEXT_CHARS]
            truncated = True
            warnings_list.append(
                f"Extracted text truncated to {MAX_OCR_TEXT_CHARS} characters."
            )

        # Fail-closed sanitization before returning or framing.
        sanitized = self.boundary_guard.scan_outbound(
            raw_text, destination="vision:ocr"
        )
        sanitized = self.stripper.strip(sanitized)
        sanitized = _mask_paths(sanitized).strip()
        wrapped = wrap_untrusted_content(
            sanitized, source="tom_vision_ocr", data_type="ocr"
        )

        result = OCRResult(
            text=sanitized,
            untrusted_content=wrapped,
            backend=self.backend.name,
            language=language,
            original_format=orig_fmt,
            width=width,
            height=height,
            duration_ms=duration_ms,
            truncated=truncated,
            warnings=tuple(warnings_list),
        )
        logger.info("Local OCR completed: %s", result)
        return result


__all__ = [
    "LocalOCRService",
    "MAX_OCR_TEXT_CHARS",
    "MockOCRBackend",
    "OCRBackend",
    "OCRBackendUnavailableError",
    "OCRError",
    "OCRResult",
    "OCRTimeoutError",
    "TesseractOCRBackend",
]
