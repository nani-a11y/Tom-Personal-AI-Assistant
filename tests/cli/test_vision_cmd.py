"""CLI integration tests for ``jarvis vision`` (Phase 9)."""

from __future__ import annotations

import io
import json
from pathlib import Path
from unittest.mock import MagicMock, patch

from click.testing import CliRunner
from PIL import Image

from openjarvis.cli import cli
from openjarvis.vision.ocr import OCRResult
from openjarvis.vision.service import VisionAnalysisResult, VisionStatus


def _png_file(path: Path) -> Path:
    buf = io.BytesIO()
    Image.new("RGB", (16, 16), (0, 128, 255)).save(buf, format="PNG")
    path.write_bytes(buf.getvalue())
    return path


def _mock_status() -> VisionStatus:
    return VisionStatus(
        ollama_host="http://127.0.0.1:11434",
        ollama_reachable=True,
        vision_models=("moondream",),
        installed_models=("qwen2.5:3b", "moondream"),
        ocr_available=False,
        ocr_backend="tesseract",
        screenshot_backend_available=True,
        camera_backend_available=True,
        webcam_streaming_supported=False,
        error=None,
    )


def _mock_analysis(text: str = "A blue square.") -> VisionAnalysisResult:
    return VisionAnalysisResult(
        text=text,
        untrusted_content=(
            f'<untrusted_content source="tom_vision_image" type="image">\n'
            f"{text}\n</untrusted_content>"
        ),
        model="moondream",
        source="image",
        image_format="JPEG",
        width=16,
        height=16,
    )


class TestVisionCLI:
    """Verify all ``jarvis vision`` subcommands and error reporting."""

    def test_status_text_and_json(self):
        runner = CliRunner()
        mock_svc = MagicMock()
        mock_svc.status.return_value = _mock_status()

        with patch("openjarvis.cli.vision_cmd._make_service", return_value=mock_svc):
            res = runner.invoke(cli, ["vision", "status"])
            assert res.exit_code == 0
            assert "moondream" in res.output
            assert "streaming not implemented" in res.output

            res_json = runner.invoke(cli, ["vision", "status", "--json"])
            assert res_json.exit_code == 0
            data = json.loads(res_json.output)
            assert data["vision_models"] == ["moondream"]
            assert data["webcam_streaming_supported"] is False

    def test_describe_ask_diagram_commands(self, tmp_path: Path):
        img = _png_file(tmp_path / "sample.png")
        runner = CliRunner()
        mock_svc = MagicMock()
        mock_svc.describe_image.return_value = _mock_analysis("Blue image.")
        mock_svc.ask_image.return_value = _mock_analysis("It is blue.")
        mock_svc.interpret_diagram.return_value = _mock_analysis("Observed: box.")

        with patch("openjarvis.cli.vision_cmd._make_service", return_value=mock_svc):
            r1 = runner.invoke(cli, ["vision", "describe", str(img)])
            assert r1.exit_code == 0 and "Blue image." in r1.output

            r2 = runner.invoke(cli, ["vision", "ask", str(img), "What color?"])
            assert r2.exit_code == 0 and "It is blue." in r2.output

            r3 = runner.invoke(cli, ["vision", "diagram", str(img)])
            assert r3.exit_code == 0 and "Observed: box." in r3.output

    def test_ocr_command_json_and_unavailable_error(self, tmp_path: Path):
        img = _png_file(tmp_path / "doc.png")
        runner = CliRunner()
        mock_svc = MagicMock()
        mock_svc.extract_text.return_value = OCRResult(
            text="Hello OCR",
            untrusted_content=(
                '<untrusted_content source="tom_vision_ocr" type="ocr">\n'
                "Hello OCR\n</untrusted_content>"
            ),
            backend="mock_ocr",
            language="eng",
            original_format="PNG",
            width=16,
            height=16,
            duration_ms=12,
        )

        with patch("openjarvis.cli.vision_cmd._make_service", return_value=mock_svc):
            res = runner.invoke(cli, ["vision", "ocr", str(img), "--json"])
            assert res.exit_code == 0
            data = json.loads(res.output)
            assert data["text"] == "Hello OCR"
            assert data["backend"] == "mock_ocr"

        from openjarvis.vision.ocr import OCRBackendUnavailableError

        mock_svc.extract_text.side_effect = OCRBackendUnavailableError("no tesseract")
        with patch("openjarvis.cli.vision_cmd._make_service", return_value=mock_svc):
            res_err = runner.invoke(cli, ["vision", "ocr", str(img)])
            assert res_err.exit_code != 0
            assert "no tesseract" in res_err.output

    def test_screenshot_and_camera_fail_closed_in_non_tty(self):
        runner = CliRunner()
        res_s = runner.invoke(cli, ["vision", "screenshot"])
        assert res_s.exit_code != 0

        res_c = runner.invoke(cli, ["vision", "camera"])
        assert res_c.exit_code != 0
