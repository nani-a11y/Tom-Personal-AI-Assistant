# Local Computer Vision & Multimodal Understanding (Phase 9)

## Overview

Phase 9 integrates Tom's existing low-level vision primitives into a unified, strictly local-only visual understanding subsystem with optional offline document OCR and a dedicated `jarvis vision` CLI group.

No cloud APIs, remote image uploads, telemetry uploads, proxy routing, or automatic model downloads are used.

## Architecture & Reuse

Instead of introducing a parallel inference stack, `src/openjarvis/vision/service.py` (`LocalVisionService`) composes the existing repository components:

| Capability | Module | Notes |
| :--- | :--- | :--- |
| Image validation & decoding | `openjarvis.vision.processor` (`ImageProcessor`) | Magic-byte check (PNG/JPEG/WebP/GIF), Pillow agreement, 10 MB raw limit, 16 MP pixel limit, scoped `DecompressionBombWarning` escalation, animated frame 0 only, 1024×1024 downsample, 1 MB encoded output limit |
| Safe filesystem & temp files | `openjarvis.vision.file_interface` (`SafeImageFileInterface`) | Descriptor-relative `O_NOFOLLOW`, symlink/traversal rejection, `0700` cache dir, `0600` temp files, guaranteed cleanup, redacted logs |
| Local vision inference | `openjarvis.orchestration.agents.vision_agent` (`TomVisionAgent`) + `openjarvis.engine.ollama` (`OllamaEngine`) | Loopback-only Ollama host check, `trust_env=False` (no ambient proxy leakage), verified multimodal capability check, zero automatic downloads |
| Local document OCR (optional) | `openjarvis.vision.ocr` (`LocalOCRService`, `TesseractOCRBackend`) | Optional `pytesseract` + local `tesseract` binary; EXIF rotation (`ImageOps.exif_transpose`); explicit unavailability error (never falls back to cloud) |
| Screenshot capture | `openjarvis.vision.screen_capture` (`ScreenCaptureService`) | On-demand single-frame only; requires interactive `HumanInteractiveToken` via `PermissionManager` |
| Webcam capture foundation | `openjarvis.vision.camera_capture` (`WebcamCaptureService`) | On-demand single-frame only (`ffmpeg -frames:v 1`); requires interactive `HumanInteractiveToken` before probing `/dev/video*`; never persists frames by default |

## Model & OCR Selection (8 GB RAM / CPU-Only)

- **Vision models:** Tom inspects local Ollama `/api/tags` metadata (`capabilities` / `details.families`) and never downloads weights automatically. On 8 GB RAM / CPU-only laptops, lightweight local vision models (such as `moondream` or quantized `llava` variants) should be pulled manually only when needed:
  ```bash
  ollama pull moondream
  ```
  *Note:* Neither `llama3.2:3b` nor `qwen2.5:3b` reports vision capability metadata; `jarvis vision status` reports this explicitly.
- **Document OCR:** Optional `tesseract-ocr` OS package + `pytesseract` Python wrapper were selected over heavy deep-learning OCR frameworks (`easyocr`, `rapidocr_onnxruntime`) to avoid adding PyTorch/ONNX memory overhead and large weight downloads on 8 GB CPU-only systems:
  ```bash
  sudo apt install tesseract-ocr
  pip install pytesseract
  ```
  When absent, `jarvis vision ocr` fails cleanly with `OCRBackendUnavailableError` and never calls a remote service.

## Security & Privacy Controls

- **Local-only enforcement:** `validate_local_ollama_host()` rejects non-loopback hosts, credentials, queries, fragments, and non-HTTP(S) schemes. Injected engines with `is_cloud=True` are rejected. `OllamaEngine` is constructed with `trust_env=False`.
- **Untrusted visual data:** All model outputs and OCR text pass through fail-closed `BoundaryGuard(mode="redact", require_scanners=True)`, `CredentialStripper`, local home-path masking (`~/`), and `<untrusted_content>` framing (`tom_vision_image`, `tom_vision_diagram`, `tom_vision_screenshot`, `tom_vision_ocr`). Embedded text can never trigger tools or override system instructions.
- **Bounded resources:** `MAX_CONCURRENT_VISION_OPS = 1` serializes vision inference to avoid RAM spikes on 8 GB CPU-only hosts.
- **Consent gates:** `screenshot` and `camera` require a genuine interactive TTY confirmation via `PermissionManager.create_cli_confirmation_callback()` (no `--yes` bypass flag).
- **MCP isolation:** No MCP tools were added; the existing nine-tool MCP contract and the submitted Agensi v1.0 skill package remain unchanged. Camera access is never exposed to external MCP clients.
- **Redacted logging:** Image bytes, base64 payloads, extracted OCR text, and absolute private paths are never emitted in `__repr__`, `__str__`, or logs.

## CLI Usage

```bash
jarvis vision status [--json]
jarvis vision describe path/to/image.png [--model moondream]
jarvis vision ask path/to/image.png "What error message is shown?"
jarvis vision diagram path/to/chart.png [--question "What is the main trend?"]
jarvis vision ocr path/to/document.png [--lang eng] [--json]
jarvis vision screenshot [--question "Summarize the active error"]
jarvis vision camera [--device /dev/video0] [--question "Describe what you see"]
```

## Supported Formats & Limitations

- **Supported formats:** PNG, JPEG, WebP, GIF (validated by magic bytes and Pillow decoder agreement; animated images process frame 0 only).
- **OCR:** Single-frame document images only; multi-page PDF parsing belongs to the existing `pdfplumber` document pipeline (`memory-pdf` extra).
- **Webcam:** Single-frame on-demand local capture only (`ffmpeg` + V4L2). Continuous webcam streaming is **not** implemented in Phase 9.
- **Hardware testing:** Live inference with a vision-capable Ollama model and live OCR with `tesseract` require the user to install those optional components locally; deterministic unit tests use `MockOCRBackend` and mocked engines so CI requires no model downloads or camera hardware.
