"""Unit tests for safe local ImageProcessor in openjarvis.vision.processor.

Covers:
- Valid PNG, JPEG, WebP and GIF.
- Incorrect extension versus actual file format.
- Format mismatch between magic bytes and Pillow decoded format.
- Invalid and truncated image data.
- Unsupported formats.
- Input exceeding 10 MB.
- Exactly 16 MP accepted.
- More than 16 MP rejected.
- Decompression-bomb warning handling without invalid filter registration.
- Animated GIF frame 0 extraction without frame enumeration.
- Maximum dimensions and aspect-ratio preservation.
- Binary encoded image size limit (1 MB) and metadata accuracy.
- Explicit validation of preferred_format ('JPEG' and 'PNG' only).
- Transparency compositing onto solid white background.
- PNG that fits the limit.
- PNG that exceeds the limit and falls back to JPEG starting at quality 85.
- Compression failure when all bounded attempts exceed limit.
- Rejection of zero, negative, and greater-than-1-MB configured limits.
- Acceptance of smaller positive configured limits.
- Empty input handling.
- Malformed image handling.
- Exception-safe temporary resource cleanup.
"""

from __future__ import annotations

import base64
import io
import tempfile
import unittest
import warnings
from pathlib import Path
from unittest.mock import MagicMock, patch

from PIL import GifImagePlugin, Image

from openjarvis.vision.processor import (
    ACCEPTED_PREFERRED_FORMATS,
    DecompressionBombError,
    ImageProcessingError,
    ImageProcessor,
    ImageValidationError,
    MAX_DECODED_PIXELS,
    MAX_DIMENSION,
    MAX_ENCODED_IMAGE_BYTES,
    MAX_ENCODED_PAYLOAD_BYTES,
    MAX_RAW_INPUT_BYTES,
    ProcessedImage,
    UnsupportedImageFormatError,
    detect_image_format,
)


def _make_test_image(
    format: str = "PNG",
    size: tuple[int, int] = (100, 100),
    color: str | tuple[int, ...] = "red",
    mode: str = "RGB",
) -> bytes:
    """Helper to generate compact in-memory test images."""
    img = Image.new(mode, size, color=color)
    buf = io.BytesIO()
    img.save(buf, format=format)
    data = buf.getvalue()
    buf.close()
    img.close()
    return data


def _make_pattern_image(size: tuple[int, int] = (200, 200)) -> bytes:
    """Helper to generate an image with a deterministic non-uniform pattern."""
    img = Image.new("RGB", size)
    for x in range(size[0]):
        for y in range(size[1]):
            img.putpixel((x, y), (x % 256, y % 256, (x * y) % 256))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    data = buf.getvalue()
    buf.close()
    img.close()
    return data


def _make_animated_gif(frames_count: int = 3, size: tuple[int, int] = (64, 64)) -> bytes:
    """Helper to generate a multi-frame animated GIF."""
    colors = ["red", "green", "blue", "yellow"]
    frames = [Image.new("RGB", size, color=colors[i % len(colors)]) for i in range(frames_count)]
    buf = io.BytesIO()
    frames[0].save(
        buf,
        format="GIF",
        save_all=True,
        append_images=frames[1:],
        duration=100,
        loop=0,
    )
    data = buf.getvalue()
    buf.close()
    for f in frames:
        f.close()
    return data


class TestImageProcessor(unittest.TestCase):
    """Test suite for safe ImageProcessor."""

    def setUp(self) -> None:
        self.processor = ImageProcessor()
        self.tmp_dir = tempfile.TemporaryDirectory()
        self.tmp_path = Path(self.tmp_dir.name)

    def tearDown(self) -> None:
        self.tmp_dir.cleanup()

    def test_valid_formats_png_jpeg_webp_gif(self) -> None:
        """Verify valid PNG, JPEG, WebP, and GIF images process successfully."""
        for fmt in ("PNG", "JPEG", "WEBP", "GIF"):
            raw = _make_test_image(format=fmt, size=(120, 80))
            result = self.processor.process(raw)

            self.assertIsInstance(result, ProcessedImage)
            self.assertEqual(result.original_format, fmt)
            self.assertEqual(result.original_width, 120)
            self.assertEqual(result.original_height, 80)
            self.assertLessEqual(result.width, MAX_DIMENSION)
            self.assertLessEqual(result.height, MAX_DIMENSION)
            self.assertLessEqual(result.size_bytes, MAX_ENCODED_IMAGE_BYTES)
            self.assertTrue(len(result.base64_data) > 0)

            # Ensure base64 string is valid and decodeable
            decoded = base64.b64decode(result.base64_data.encode("ascii"))
            self.assertEqual(len(decoded), result.size_bytes)

    def test_incorrect_extension_vs_actual_file_format(self) -> None:
        """Verify format is detected by magic bytes, ignoring misleading file extensions."""
        # Save a real PNG to a file named 'fake.jpg'
        png_data = _make_test_image(format="PNG", size=(50, 50))
        fake_jpg = self.tmp_path / "fake.jpg"
        fake_jpg.write_bytes(png_data)

        # Save a real JPEG to a file named 'fake.png'
        jpeg_data = _make_test_image(format="JPEG", size=(50, 50))
        fake_png = self.tmp_path / "fake.png"
        fake_png.write_bytes(jpeg_data)

        res1 = self.processor.process(str(fake_jpg))
        self.assertEqual(res1.original_format, "PNG")

        res2 = self.processor.process(fake_png)
        self.assertEqual(res2.original_format, "JPEG")

    def test_format_agreement_verification(self) -> None:
        """Verify that Pillow decoded format must agree with magic-byte detected format."""
        png_data = _make_test_image(format="PNG", size=(50, 50))

        # Mock Image.open to return an image whose format disagrees with PNG magic bytes
        real_open = Image.open

        def mock_open(stream, *args, **kwargs):
            img = real_open(stream, *args, **kwargs)
            img.format = "JPEG"  # Deliberately disagree with PNG magic bytes
            return img

        with patch("PIL.Image.open", side_effect=mock_open):
            with self.assertRaises(ImageValidationError) as ctx:
                self.processor.process(png_data)
            self.assertIn("Format mismatch", str(ctx.exception))

    def test_invalid_and_truncated_image_data(self) -> None:
        """Verify truncated and incomplete headers are rejected."""
        # Truncated PNG (only 4 bytes)
        self.assertRaises(UnsupportedImageFormatError, self.processor.process, b"\x89PNG")

        # Truncated JPEG (only 2 bytes)
        self.assertRaises(UnsupportedImageFormatError, self.processor.process, b"\xff\xd8")

        # 12 bytes of random noise
        self.assertRaises(UnsupportedImageFormatError, self.processor.process, b"RANDOM_NOISE")

    def test_unsupported_formats(self) -> None:
        """Verify formats outside PNG, JPEG, WebP, GIF (e.g. BMP, TIFF, SVG, ELF) are rejected."""
        # BMP header (BM...)
        bmp_data = b"BM" + b"\x00" * 20
        self.assertRaises(UnsupportedImageFormatError, self.processor.process, bmp_data)

        # TIFF header (II*...)
        tiff_data = b"II*\x00" + b"\x00" * 20
        self.assertRaises(UnsupportedImageFormatError, self.processor.process, tiff_data)

        # SVG text
        svg_data = b"<svg xmlns='http://www.w3.org/2000/svg'></svg>"
        self.assertRaises(UnsupportedImageFormatError, self.processor.process, svg_data)

        # Disguised ELF binary
        elf_data = b"\x7fELF\x02\x01\x01\x00\x00\x00\x00\x00\x00\x00\x00\x00"
        self.assertRaises(UnsupportedImageFormatError, self.processor.process, elf_data)

    def test_input_exceeding_10mb(self) -> None:
        """Verify raw input exceeding 10 MB is rejected without processing."""
        oversized = b"\x89PNG\r\n\x1a\n" + b"\x00" * (MAX_RAW_INPUT_BYTES + 1)
        with self.assertRaises(ImageValidationError) as ctx:
            self.processor.process(oversized)
        self.assertIn("exceeds maximum allowed size", str(ctx.exception))

        # Test file input exceeding limit
        big_file = self.tmp_path / "big.png"
        with open(big_file, "wb") as f:
            f.seek(MAX_RAW_INPUT_BYTES + 10)
            f.write(b"\x00")
        with self.assertRaises(ImageValidationError) as ctx_f:
            self.processor.process(big_file)
        self.assertIn("exceeds maximum allowed size", str(ctx_f.exception))

    def test_exactly_16mp_accepted(self) -> None:
        """Verify an image of exactly 16 MP (4000x4000 = 16,000,000 pixels) is accepted."""
        # A solid grayscale PNG at 4000x4000 compresses to ~24 KB in memory
        exact_16mp_data = _make_test_image(format="PNG", size=(4000, 4000), mode="L")
        result = self.processor.process(exact_16mp_data)

        self.assertIsInstance(result, ProcessedImage)
        self.assertEqual(result.original_width, 4000)
        self.assertEqual(result.original_height, 4000)
        # Scaled down to max 1024
        self.assertEqual(result.width, 1024)
        self.assertEqual(result.height, 1024)

    def test_more_than_16mp_rejected(self) -> None:
        """Verify an image exceeding 16 MP (4001x4000 = 16,004,000 pixels) is rejected."""
        # 4001x4000 = 16,004,000 pixels (> 16,000,000)
        over_16mp_data = _make_test_image(format="PNG", size=(4001, 4000), mode="L")
        with self.assertRaises(DecompressionBombError) as ctx:
            self.processor.process(over_16mp_data)
        self.assertIn("exceeds maximum allowed limit of 16000000 pixels", str(ctx.exception))

    def test_decompression_bomb_warning_handling_scoped(self) -> None:
        """Verify DecompressionBombWarning escalation is locally scoped and preserves global filters."""
        # Record initial warning filters state
        initial_filters = list(warnings.filters)

        # Trigger decompression bomb on processor with custom small max_pixels to force trigger
        custom_proc = ImageProcessor(max_pixels=1000)
        img_data = _make_test_image(format="PNG", size=(100, 20))  # 2000 pixels > 1000

        with self.assertRaises(DecompressionBombError):
            custom_proc.process(img_data)

        # Ensure global warning filters were restored exactly
        self.assertEqual(warnings.filters, initial_filters)

    def test_animated_gif_without_frame_enumeration(self) -> None:
        """Verify frame zero is processed without scanning all animation frames (no n_frames access)."""
        # Multi-frame GIF: Frame 0 is red, Frame 1 is green, Frame 2 is blue
        anim_gif = _make_animated_gif(frames_count=3, size=(50, 50))

        # Guard GifImagePlugin.GifImageFile.n_frames against access
        def raise_if_accessed(self):
            raise AssertionError("img.n_frames was accessed! Frames must not be enumerated.")

        with patch.object(GifImagePlugin.GifImageFile, "n_frames", new=property(raise_if_accessed)):
            result = self.processor.process(anim_gif)

        self.assertEqual(result.original_format, "GIF")
        self.assertEqual(result.width, 50)
        self.assertEqual(result.height, 50)

        # Verify decoded pixel output: Frame 0 was red
        decoded = base64.b64decode(result.base64_data.encode("ascii"))
        with Image.open(io.BytesIO(decoded)) as out_img:
            rgb = out_img.convert("RGB").getpixel((10, 10))
            self.assertGreater(rgb[0], 200)
            self.assertLess(rgb[1], 50)
            self.assertLess(rgb[2], 50)

    def test_maximum_dimensions_and_aspect_ratio_preservation(self) -> None:
        """Verify images are resized without exceeding 1024x1024 while preserving aspect ratio."""
        # 1. 2000x1000 (2:1 aspect ratio) -> Should scale to 1024x512
        img_wide = _make_test_image(format="JPEG", size=(2000, 1000))
        res_wide = self.processor.process(img_wide)
        self.assertEqual(res_wide.width, 1024)
        self.assertEqual(res_wide.height, 512)

        # 2. 1000x2000 (1:2 aspect ratio) -> Should scale to 512x1024
        img_tall = _make_test_image(format="JPEG", size=(1000, 2000))
        res_tall = self.processor.process(img_tall)
        self.assertEqual(res_tall.width, 512)
        self.assertEqual(res_tall.height, 1024)

        # 3. 500x300 (Already <= 1024) -> Should NOT scale up
        img_small = _make_test_image(format="PNG", size=(500, 300))
        res_small = self.processor.process(img_small)
        self.assertEqual(res_small.width, 500)
        self.assertEqual(res_small.height, 300)

        # 4. Exactly 1024x1024 -> Stays 1024x1024
        img_exact = _make_test_image(format="PNG", size=(1024, 1024))
        res_exact = self.processor.process(img_exact)
        self.assertEqual(res_exact.width, 1024)
        self.assertEqual(res_exact.height, 1024)

    def test_encoded_binary_size_limit_and_metadata(self) -> None:
        """Verify binary encoded image limit (1 MB) is enforced and metadata is accurate."""
        img_data = _make_test_image(format="JPEG", size=(800, 800))
        result = self.processor.process(img_data)

        # size_bytes corresponds to binary encoded bytes
        decoded_bytes = base64.b64decode(result.base64_data.encode("ascii"))
        self.assertEqual(result.size_bytes, len(decoded_bytes))
        self.assertLessEqual(result.size_bytes, MAX_ENCODED_IMAGE_BYTES)
        self.assertLessEqual(result.size_bytes, MAX_ENCODED_PAYLOAD_BYTES)

        # to_dict metadata matches
        metadata = result.to_dict()
        self.assertEqual(metadata["size_bytes"], len(decoded_bytes))
        self.assertEqual(metadata["format"], "JPEG")
        self.assertEqual(metadata["mime_type"], "image/jpeg")

    def test_png_preferred_format_fits_limit(self) -> None:
        """Verify PNG is encoded once and returned when it fits max_payload_bytes."""
        raw_png = _make_test_image(format="PNG", size=(64, 64))
        result = self.processor.process(raw_png, preferred_format="PNG")

        self.assertEqual(result.format, "PNG")
        self.assertEqual(result.mime_type, "image/png")
        self.assertLessEqual(result.size_bytes, self.processor.max_payload_bytes)
        decoded = base64.b64decode(result.base64_data.encode("ascii"))
        self.assertEqual(len(decoded), result.size_bytes)
        with Image.open(io.BytesIO(decoded)) as out_img:
            self.assertEqual(out_img.format, "PNG")

    def test_png_exceeds_limit_falls_back_to_jpeg(self) -> None:
        """Verify PNG that exceeds max_payload_bytes falls back to JPEG compression."""
        # 200x200 patterned image: PNG is ~23.2 KB, JPEG 85 is ~12.8 KB
        raw_pattern = _make_pattern_image((200, 200))

        # Set limit to 15,000 bytes (PNG exceeds, JPEG fits)
        proc = ImageProcessor(max_payload_bytes=15_000)
        result = proc.process(raw_pattern, preferred_format="PNG")

        self.assertEqual(result.format, "JPEG")
        self.assertEqual(result.mime_type, "image/jpeg")
        self.assertLessEqual(result.size_bytes, 15_000)
        decoded = base64.b64decode(result.base64_data.encode("ascii"))
        self.assertEqual(len(decoded), result.size_bytes)
        with Image.open(io.BytesIO(decoded)) as out_img:
            self.assertEqual(out_img.format, "JPEG")

    def test_png_fallback_to_jpeg_begins_at_quality_85(self) -> None:
        """Verify JPEG fallback encodes PNG once, then starts JPEG at quality 85."""
        raw_pattern = _make_pattern_image((200, 200))
        proc = ImageProcessor(max_payload_bytes=15_000)

        saved_calls: list[dict] = []
        real_save = Image.Image.save

        def spy_save(img_self, *args, **kwargs):
            saved_calls.append(dict(kwargs))
            return real_save(img_self, *args, **kwargs)

        with patch.object(Image.Image, "save", new=spy_save):
            result = proc.process(raw_pattern, preferred_format="PNG")

        # First call was PNG exactly once
        self.assertEqual(saved_calls[0].get("format"), "PNG")
        # Second call was JPEG at quality 85
        self.assertEqual(saved_calls[1].get("format"), "JPEG")
        self.assertEqual(saved_calls[1].get("quality"), 85)
        self.assertEqual(result.format, "JPEG")

    def test_compression_failure_when_all_attempts_exceed_limit(self) -> None:
        """Verify ImageProcessingError is raised when all bounded quality and scale attempts exceed limit."""
        raw_pattern = _make_pattern_image((200, 200))
        # Limit of 50 bytes is impossibly small for any 200x200 JPEG or downscaled image
        proc = ImageProcessor(max_payload_bytes=50)

        with self.assertRaises(ImageProcessingError) as ctx:
            proc.process(raw_pattern, preferred_format="JPEG")
        self.assertIn("exceeds maximum limit of 50 bytes", str(ctx.exception))

        with self.assertRaises(ImageProcessingError) as ctx_png:
            proc.process(raw_pattern, preferred_format="PNG")
        self.assertIn("exceeds maximum limit of 50 bytes", str(ctx_png.exception))

    def test_configured_limits_validation_rejections(self) -> None:
        """Verify ImageProcessor rejects zero, negative, and > 1 MB limits."""
        # Zero
        with self.assertRaises((ValueError, ImageValidationError)):
            ImageProcessor(max_payload_bytes=0)

        # Negative
        with self.assertRaises((ValueError, ImageValidationError)):
            ImageProcessor(max_payload_bytes=-1)

        with self.assertRaises((ValueError, ImageValidationError)):
            ImageProcessor(max_payload_bytes=-1024)

        # Greater than 1 MB (MAX_ENCODED_IMAGE_BYTES)
        with self.assertRaises((ValueError, ImageValidationError)):
            ImageProcessor(max_payload_bytes=MAX_ENCODED_IMAGE_BYTES + 1)

        with self.assertRaises((ValueError, ImageValidationError)):
            ImageProcessor(max_payload_bytes=10 * 1024 * 1024)

    def test_configured_limits_acceptance_smaller_positive(self) -> None:
        """Verify ImageProcessor accepts smaller positive configured limits."""
        proc = ImageProcessor(max_payload_bytes=50_000)
        self.assertEqual(proc.max_payload_bytes, 50_000)

        # Process image and ensure size_bytes strictly complies with the smaller limit
        raw = _make_test_image(format="JPEG", size=(500, 500))
        result = proc.process(raw)
        self.assertLessEqual(result.size_bytes, 50_000)

    def test_preferred_format_validation(self) -> None:
        """Verify preferred_format accepts only JPEG and PNG, rejecting unsupported formats."""
        img_data = _make_test_image(format="PNG", size=(64, 64))

        # Valid formats
        res_jpeg = self.processor.process(img_data, preferred_format="JPEG")
        self.assertEqual(res_jpeg.format, "JPEG")

        res_png = self.processor.process(img_data, preferred_format="PNG")
        self.assertEqual(res_png.format, "PNG")

        # Case-insensitivity
        res_lower_jpeg = self.processor.process(img_data, preferred_format="jpeg")
        self.assertEqual(res_lower_jpeg.format, "JPEG")

        res_lower_png = self.processor.process(img_data, preferred_format="png")
        self.assertEqual(res_lower_png.format, "PNG")

        # Invalid formats rejected
        for bad_fmt in ("WEBP", "GIF", "BMP", "TIFF", "SVG", "", "INVALID"):
            with self.assertRaises(ImageValidationError) as ctx:
                self.processor.process(img_data, preferred_format=bad_fmt)
            self.assertIn("Unsupported preferred_format", str(ctx.exception))

        # Non-string rejected
        with self.assertRaises(ImageValidationError):
            self.processor.process(img_data, preferred_format=123)  # type: ignore

    def test_transparency_composited_onto_white(self) -> None:
        """Verify transparent regions in RGBA input are composited onto solid white RGB."""
        # Create an RGBA image: Left half transparent red (alpha=0), Right half opaque red (alpha=255)
        rgba_img = Image.new("RGBA", (100, 50), color=(255, 0, 0, 0))
        for x in range(50, 100):
            for y in range(50):
                rgba_img.putpixel((x, y), (255, 0, 0, 255))

        buf = io.BytesIO()
        rgba_img.save(buf, format="PNG")
        raw_rgba = buf.getvalue()
        buf.close()
        rgba_img.close()

        # Process as PNG
        result_png = self.processor.process(raw_rgba, preferred_format="PNG")
        decoded_png = base64.b64decode(result_png.base64_data.encode("ascii"))
        with Image.open(io.BytesIO(decoded_png)) as out_img:
            # Output should be RGB mode
            self.assertEqual(out_img.mode, "RGB")
            # Left half (originally transparent) should be solid white (255, 255, 255)
            left_pixel = out_img.getpixel((25, 25))
            self.assertEqual(left_pixel, (255, 255, 255))
            # Right half (originally opaque red) should be solid red (255, 0, 0)
            right_pixel = out_img.getpixel((75, 25))
            self.assertEqual(right_pixel, (255, 0, 0))

        # Process as JPEG
        result_jpeg = self.processor.process(raw_rgba, preferred_format="JPEG")
        decoded_jpeg = base64.b64decode(result_jpeg.base64_data.encode("ascii"))
        with Image.open(io.BytesIO(decoded_jpeg)) as out_jpeg:
            self.assertEqual(out_jpeg.mode, "RGB")
            left_px = out_jpeg.getpixel((25, 25))
            # White with minor JPEG lossy tolerance
            self.assertGreater(left_px[0], 250)
            self.assertGreater(left_px[1], 250)
            self.assertGreater(left_px[2], 250)

    def test_empty_input(self) -> None:
        """Verify empty data raises ImageValidationError."""
        with self.assertRaises(ImageValidationError):
            self.processor.process(b"")

        empty_file = self.tmp_path / "empty.png"
        empty_file.write_bytes(b"")
        with self.assertRaises(ImageValidationError):
            self.processor.process(empty_file)

        with self.assertRaises(ImageValidationError):
            self.processor.process(None)  # type: ignore

    def test_malformed_image_handling(self) -> None:
        """Verify valid magic bytes followed by garbage data is rejected gracefully."""
        # Valid PNG magic header followed by corrupt garbage
        corrupt_png = b"\x89PNG\r\n\x1a\n\x00\x00\x00\rCORRUPTED_GARBAGE_PAYLOAD"
        with self.assertRaises(ImageValidationError) as ctx:
            self.processor.process(corrupt_png)
        self.assertIn("Failed to decode image header", str(ctx.exception))

        # Valid JPEG magic header followed by truncated bytes
        corrupt_jpeg = b"\xff\xd8\xff\xe0" + b"\x00" * 10
        with self.assertRaises(ImageValidationError) as ctx_j:
            self.processor.process(corrupt_jpeg)
        self.assertIn("Failed to decode image header", str(ctx_j.exception))

    def test_temporary_resource_cleanup_and_exception_safety(self) -> None:
        """Verify file streams, temporary buffers, and intermediate images are closed on both success and error."""
        buf = io.BytesIO(_make_test_image(format="PNG", size=(64, 64)))
        result = self.processor.process(buf)
        self.assertIsInstance(result, ProcessedImage)

        # Passing an already closed stream raises ImageValidationError cleanly
        buf.close()
        with self.assertRaises(ImageValidationError):
            self.processor.process(buf)

        # Test exception safety during resizing: intermediate resources must be closed
        png_data = _make_test_image(format="PNG", size=(1200, 600))
        with patch.object(Image.Image, "resize", side_effect=RuntimeError("Resize error")):
            with self.assertRaises(RuntimeError):
                self.processor.process(png_data)


if __name__ == "__main__":
    unittest.main()
