"""CLI commands for Tom's local-only computer vision & OCR capabilities."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Optional

import click


def _make_service(model: Optional[str] = None, ollama_host: Optional[str] = None):
    from openjarvis.automation.file_ops import SafeFileOperations
    from openjarvis.automation.permissions import PermissionManager
    from openjarvis.vision.file_interface import SafeImageFileInterface
    from openjarvis.vision.service import LocalVisionService

    pm = PermissionManager()
    safe_ops = SafeFileOperations(allowed_dirs=[Path.cwd()], permission_manager=pm)
    file_iface = SafeImageFileInterface(
        safe_file_ops=safe_ops,
        permission_manager=pm,
    )
    kwargs = {
        "permission_manager": pm,
        "file_interface": file_iface,
    }
    if model:
        kwargs["model"] = model
    if ollama_host:
        kwargs["ollama_host"] = ollama_host
    return LocalVisionService(**kwargs)


def _handle_error(exc: Exception) -> None:
    click.echo(f"Error: {exc}", err=True)
    sys.exit(1)


@click.group(help="Local-only computer vision, OCR, and multimodal understanding.")
def vision() -> None:
    """Inspect local images, diagrams, documents, screenshots, and webcam frames."""


@vision.command(
    "status", help="Check local vision, OCR, screenshot, and camera readiness."
)
@click.option("--json", "as_json", is_flag=True, help="Output JSON status.")
@click.option("--host", "ollama_host", default=None, help="Local loopback Ollama URL.")
def status_cmd(as_json: bool, ollama_host: Optional[str]) -> None:
    """Show offline-safe vision readiness without downloads or camera probing."""
    try:
        svc = _make_service(ollama_host=ollama_host)
        st = svc.status()
    except Exception as exc:
        _handle_error(exc)
        return

    if as_json:
        click.echo(
            json.dumps(
                {
                    "ollama_host": st.ollama_host,
                    "ollama_reachable": st.ollama_reachable,
                    "vision_models": list(st.vision_models),
                    "installed_models": list(st.installed_models),
                    "ocr_available": st.ocr_available,
                    "ocr_backend": st.ocr_backend,
                    "screenshot_backend_available": st.screenshot_backend_available,
                    "camera_backend_available": st.camera_backend_available,
                    "webcam_streaming_supported": st.webcam_streaming_supported,
                    "error": st.error,
                },
                indent=2,
            )
        )
        return

    click.echo(f"Ollama host:       {st.ollama_host}")
    click.echo(f"Ollama reachable:  {'yes' if st.ollama_reachable else 'no'}")
    models_str = ", ".join(st.vision_models) if st.vision_models else "none"
    click.echo(f"Vision models:     {models_str}")
    click.echo(
        f"OCR backend:       {st.ocr_backend} "
        f"({'available' if st.ocr_available else 'not installed'})"
    )
    click.echo(
        f"Screenshot ready:  {'yes' if st.screenshot_backend_available else 'no'}"
    )
    cam_state = "ffmpeg available" if st.camera_backend_available else "missing"
    click.echo(
        f"Camera backend:    {cam_state} (single-frame only; streaming not implemented)"
    )
    if st.error:
        click.echo(f"Note:              {st.error}")


@vision.command("describe", help="Describe a local image using a local vision model.")
@click.argument("image_path", type=click.Path(dir_okay=False, path_type=Path))
@click.option("--model", default=None, help="Configured local vision model name.")
@click.option("--host", "ollama_host", default=None, help="Local loopback Ollama URL.")
def describe_cmd(
    image_path: Path, model: Optional[str], ollama_host: Optional[str]
) -> None:
    try:
        svc = _make_service(model=model, ollama_host=ollama_host)
        res = svc.describe_image(image_path)
    except Exception as exc:
        _handle_error(exc)
        return
    click.echo(res.text)


@vision.command("ask", help="Ask a question about a local image.")
@click.argument("image_path", type=click.Path(dir_okay=False, path_type=Path))
@click.argument("question", type=str)
@click.option("--model", default=None, help="Configured local vision model name.")
@click.option("--host", "ollama_host", default=None, help="Local loopback Ollama URL.")
def ask_cmd(
    image_path: Path,
    question: str,
    model: Optional[str],
    ollama_host: Optional[str],
) -> None:
    try:
        svc = _make_service(model=model, ollama_host=ollama_host)
        res = svc.ask_image(image_path, question)
    except Exception as exc:
        _handle_error(exc)
        return
    click.echo(res.text)


@vision.command(
    "diagram",
    help="Interpret a diagram, chart, or visual layout (Observed vs Inferred).",
)
@click.argument("image_path", type=click.Path(dir_okay=False, path_type=Path))
@click.option("--question", default=None, help="Optional specific question.")
@click.option("--model", default=None, help="Configured local vision model name.")
@click.option("--host", "ollama_host", default=None, help="Local loopback Ollama URL.")
def diagram_cmd(
    image_path: Path,
    question: Optional[str],
    model: Optional[str],
    ollama_host: Optional[str],
) -> None:
    try:
        svc = _make_service(model=model, ollama_host=ollama_host)
        res = svc.interpret_diagram(image_path, question=question)
    except Exception as exc:
        _handle_error(exc)
        return
    click.echo(res.text)


@vision.command("ocr", help="Extract text from a local document image offline.")
@click.argument("image_path", type=click.Path(dir_okay=False, path_type=Path))
@click.option(
    "--lang", default="eng", show_default=True, help="Tesseract language code."
)
@click.option("--json", "as_json", is_flag=True, help="Output structured JSON.")
def ocr_cmd(image_path: Path, lang: str, as_json: bool) -> None:
    try:
        svc = _make_service()
        res = svc.extract_text(image_path, language=lang)
    except Exception as exc:
        _handle_error(exc)
        return

    if as_json:
        click.echo(json.dumps(res.to_dict(), indent=2))
        return
    click.echo(res.text)


@vision.command(
    "screenshot",
    help="Capture one screenshot (interactive confirmation required) and analyze it.",
)
@click.option(
    "--question", default=None, help="Optional question about the screenshot."
)
@click.option("--model", default=None, help="Configured local vision model name.")
@click.option("--host", "ollama_host", default=None, help="Local loopback Ollama URL.")
def screenshot_cmd(
    question: Optional[str], model: Optional[str], ollama_host: Optional[str]
) -> None:
    """Consent-gated screenshot capture and local interpretation."""
    try:
        svc = _make_service(model=model, ollama_host=ollama_host)
        confirm_cb = svc.permission_manager.create_cli_confirmation_callback()
        res = svc.analyze_screenshot(
            question=question,
            confirm_callback=confirm_cb,
        )
    except Exception as exc:
        _handle_error(exc)
        return
    click.echo(res.text)


@vision.command(
    "camera",
    help="Capture one webcam frame (interactive confirmation required; unsaved).",
)
@click.option(
    "--device",
    default="/dev/video0",
    show_default=True,
    help="Local V4L2 camera device under /dev/.",
)
@click.option(
    "--question", default=None, help="Optional question to analyze the frame."
)
@click.option("--model", default=None, help="Configured local vision model name.")
@click.option("--host", "ollama_host", default=None, help="Local loopback Ollama URL.")
def camera_cmd(
    device: str,
    question: Optional[str],
    model: Optional[str],
    ollama_host: Optional[str],
) -> None:
    """Consent-gated single-frame webcam capture (continuous streaming unsupported)."""
    try:
        svc = _make_service(model=model, ollama_host=ollama_host)
        confirm_cb = svc.permission_manager.create_cli_confirmation_callback()
        cap = svc.capture_webcam_frame(
            device_path=device,
            confirm_callback=confirm_cb,
        )
        if question:
            res = svc._analyze_processed(
                cap.image,
                question,
                source="camera",
            )
            click.echo(res.text)
        else:
            click.echo(
                f"Captured single frame from {cap.target} "
                f"({cap.image.format} {cap.image.width}x{cap.image.height}, "
                f"{cap.image.size_bytes} bytes; not persisted to disk)."
            )
    except Exception as exc:
        _handle_error(exc)
        return


__all__ = ["vision"]
