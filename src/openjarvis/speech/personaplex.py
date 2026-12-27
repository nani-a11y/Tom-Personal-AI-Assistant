"""Optional, local-only NVIDIA PersonaPlex full-duplex voice backend foundation.

Upstream reference:
- Repository: https://github.com/NVIDIA/personaplex
- Inspected commit: 5eaf65760b25b076478166b62a7b84c44bb81124 (2026-12-27)
- Code license: MIT (``moshi/pyproject.toml``)
- Model weights: ``nvidia/personaplex-7b-v1`` (gated Hugging Face repo;
  governed by the NVIDIA Open Model License Agreement + CC-BY-4.0).

Design invariants:
- Zero third-party ML/audio dependencies: stdlib plus internal
  ``openjarvis.security`` helpers, with lazy imports only.
- Tom remains the central assistant; PersonaPlex is an optional voice backend
  and never replaces Tom's orchestration, memory, or tool authorization.
- Strict process isolation: upstream ``moshi-personaplex`` pins legacy
  ``numpy<2.2``, ``torch<2.5``, ``aiohttp<3.11``, and ``huggingface-hub<0.25``
  which conflict with Tom's core environment. Users on compatible NVIDIA GPUs
  (16 GB+ VRAM recommended) run ``moshi.server`` in a separate venv bound to
  loopback only.
- No automatic model downloads, no bundled/committed weights, no automatic
  license acceptance, no cloud fallback, and no ambient proxy inheritance.
- No microphone capture or audio persistence without explicit user initiation.
- All transcripts are sanitized through fail-closed
  ``BoundaryGuard(mode="redact", require_scanners=True)``, ``CredentialStripper``,
  local path masking, and ``<untrusted_content>`` framing.
"""

from __future__ import annotations

import ipaddress
import json
import logging
import os
import re
import shutil
import subprocess
import sys
import threading
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional, Tuple

from openjarvis.security.boundary import BoundaryGuard
from openjarvis.security.credential_stripper import CredentialStripper
from openjarvis.security.prompt_guard import wrap_untrusted_content

logger = logging.getLogger(__name__)

UPSTREAM_REPO_URL = "https://github.com/NVIDIA/personaplex"
UPSTREAM_INSPECTED_COMMIT = "5eaf65760b25b076478166b62a7b84c44bb81124"
UPSTREAM_MODEL_ID = "nvidia/personaplex-7b-v1"
UPSTREAM_CODE_LICENSE = "MIT"
UPSTREAM_MODEL_LICENSE = "NVIDIA Open Model License Agreement + CC-BY-4.0 (gated)"

DEFAULT_LOOPBACK_ENDPOINT = "http://127.0.0.1:8998"
DEFAULT_TIMEOUT_SECONDS = 10.0
MIN_TIMEOUT_SECONDS = 0.5
MAX_TIMEOUT_SECONDS = 60.0
DEFAULT_MAX_AUDIO_BYTES = 5 * 1024 * 1024  # 5 MiB
MAX_ALLOWED_AUDIO_BYTES = 20 * 1024 * 1024  # 20 MiB hard ceiling
DEFAULT_MAX_DURATION_SECONDS = 30.0
MAX_ALLOWED_DURATION_SECONDS = 120.0
MAX_PERSONA_PROMPT_CHARS = 1024
MAX_VOICE_PROMPT_CHARS = 128
MAX_CONCURRENT_SESSIONS = 1
MIN_RECOMMENDED_VRAM_MB = 16000
MIN_MARGINAL_VRAM_MB = 10000
FALLBACK_VOICE_STACK = "faster_whisper + kokoro_tts + ollama"

_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "::1", "localhost"})
_ALLOWED_SCHEMES = frozenset({"http", "https", "ws", "wss"})
_USER_HOME_PATH_RE = re.compile(r"(?:/home/[^/\s'\"]+|/Users/[^/\s'\"]+)")
_SAFE_VOICE_RE = re.compile(rf"^[A-Za-z0-9._-]{{1,{MAX_VOICE_PROMPT_CHARS}}}$")


class PersonaPlexError(Exception):
    """Base error for PersonaPlex integration failures (sanitized messages only)."""


class PersonaPlexPolicyError(PersonaPlexError):
    """Raised when local-only, loopback, or cloud-fallback invariants are violated."""


class PersonaPlexDependencyError(PersonaPlexError):
    """Raised when optional PersonaPlex runtime or server is unavailable."""


class PersonaPlexHardwareError(PersonaPlexError):
    """Raised when the host hardware cannot safely run PersonaPlex."""


class PersonaPlexAudioError(PersonaPlexError):
    """Raised on invalid, oversized, or unavailable audio input/output."""


class PersonaPlexBusyError(PersonaPlexError):
    """Raised when the single-session concurrency limit is exceeded."""


class PersonaPlexCancelledError(PersonaPlexError):
    """Raised when an active operation or session is cancelled."""


def _mask_paths(text: str) -> str:
    return _USER_HOME_PATH_RE.sub("<user_home>", text)


def validate_local_endpoint(endpoint: str) -> str:
    """Validate that a PersonaPlex endpoint strictly targets loopback.

    Allows only ``http``, ``https``, ``ws``, and ``wss`` schemes on
    ``127.0.0.1``, ``::1``, or ``localhost`` (or any literal loopback IP).
    Rejects credentials embedded in URLs, non-loopback hosts, and malformed ports.
    """
    if not isinstance(endpoint, str) or not endpoint.strip():
        raise PersonaPlexPolicyError("PersonaPlex endpoint cannot be empty.")

    cleaned = endpoint.strip()
    try:
        parsed = urllib.parse.urlparse(cleaned)
    except Exception as exc:
        raise PersonaPlexPolicyError("Malformed PersonaPlex endpoint URL.") from exc

    scheme = parsed.scheme.lower()
    if scheme not in _ALLOWED_SCHEMES:
        raise PersonaPlexPolicyError(
            f"Unsupported PersonaPlex scheme '{scheme}': "
            "only http, https, ws, and wss are allowed."
        )

    if parsed.username is not None or parsed.password is not None:
        raise PersonaPlexPolicyError(
            "Credentials are not allowed in PersonaPlex endpoint URLs."
        )

    hostname = (parsed.hostname or "").lower().strip("[]")
    if not hostname:
        raise PersonaPlexPolicyError("PersonaPlex endpoint must include a host.")

    is_loopback = hostname in _LOOPBACK_HOSTS
    if not is_loopback:
        try:
            is_loopback = ipaddress.ip_address(hostname).is_loopback
        except ValueError:
            is_loopback = False

    if not is_loopback:
        raise PersonaPlexPolicyError(
            f"Non-loopback PersonaPlex endpoint '{hostname}' is rejected. "
            "PersonaPlex is strictly local-only (127.0.0.1, ::1, or localhost)."
        )

    try:
        port = parsed.port
    except ValueError as exc:
        raise PersonaPlexPolicyError("Invalid port in PersonaPlex endpoint.") from exc

    if port is not None and not (1 <= port <= 65535):
        raise PersonaPlexPolicyError(
            "PersonaPlex endpoint port out of range (1-65535)."
        )

    return cleaned.rstrip("/")


def _read_linux_meminfo_mb() -> Tuple[int, int]:
    """Return ``(total_mb, available_mb)`` from ``/proc/meminfo``, or ``(0, 0)``."""
    meminfo = Path("/proc/meminfo")
    if not meminfo.exists():
        return 0, 0
    total_kb = 0
    avail_kb = 0
    try:
        for line in meminfo.read_text(encoding="utf-8", errors="ignore").splitlines():
            if line.startswith("MemTotal:"):
                total_kb = int(line.split()[1])
            elif line.startswith("MemAvailable:"):
                avail_kb = int(line.split()[1])
    except Exception:
        return 0, 0
    return total_kb // 1024, avail_kb // 1024


def _detect_nvidia_gpu() -> Tuple[bool, str, int, str]:
    """Detect NVIDIA GPU via ``nvidia-smi``.

    Returns ``(present, model_name, vram_mb, driver_version)``.
    """
    smi = shutil.which("nvidia-smi")
    if not smi:
        return False, "", 0, ""
    try:
        res = subprocess.run(
            [
                smi,
                "--query-gpu=name,memory.total,driver_version",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            check=False,
            timeout=5,
        )
        if res.returncode != 0 or not res.stdout.strip():
            return False, "", 0, ""
        first_line = res.stdout.strip().splitlines()[0]
        parts = [p.strip() for p in first_line.split(",")]
        if len(parts) < 3:
            return False, "", 0, ""
        name = parts[0]
        vram_mb = int(float(parts[1]))
        driver = parts[2]
        return True, name, vram_mb, driver
    except Exception:
        return False, "", 0, ""


def _detect_audio_devices() -> bool:
    """Return True if local audio capture/playback tooling detects devices."""
    if sys.platform == "linux":
        arecord = shutil.which("arecord")
        aplay = shutil.which("aplay")
        if arecord and aplay:
            try:
                r_in = subprocess.run(
                    [arecord, "-l"],
                    capture_output=True,
                    text=True,
                    check=False,
                    timeout=3,
                )
                r_out = subprocess.run(
                    [aplay, "-l"],
                    capture_output=True,
                    text=True,
                    check=False,
                    timeout=3,
                )
                return ("card " in r_in.stdout) and ("card " in r_out.stdout)
            except Exception:
                return False
        # Fallback: inspect ALSA proc cards contents without spawning extra tools
        cards_path = Path("/proc/asound/cards")
        if cards_path.exists():
            try:
                content = cards_path.read_text(
                    encoding="utf-8", errors="ignore"
                ).strip()
                return bool(content) and "no soundcards" not in content.lower()
            except OSError:
                return False
        return False
    return False


@dataclass(frozen=True)
class HardwareAssessment:
    """Evidence-based local hardware feasibility assessment for PersonaPlex-7B."""

    platform: str
    python_version: str
    cpu_cores: int
    ram_total_mb: int
    ram_available_mb: int
    nvidia_gpu_present: bool
    gpu_name: str
    gpu_vram_mb: int
    gpu_driver: str
    audio_devices_available: bool
    feasibility: str  # "recommended" | "marginal_offload" | "infeasible"
    reason: str
    fallback_recommendation: str = FALLBACK_VOICE_STACK

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def assess_hardware_feasibility() -> HardwareAssessment:
    """Inspect host hardware without modifying system state or loading models."""
    ram_total_mb, ram_avail_mb = _read_linux_meminfo_mb()
    has_gpu, gpu_name, vram_mb, driver = _detect_nvidia_gpu()
    audio_ok = _detect_audio_devices()
    cpu_cores = os.cpu_count() or 1
    py_ver = (
        f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}"
    )

    if has_gpu and vram_mb >= MIN_RECOMMENDED_VRAM_MB:
        feasibility = "recommended"
        reason = (
            f"NVIDIA GPU '{gpu_name}' with {vram_mb} MB VRAM meets the "
            f"{MIN_RECOMMENDED_VRAM_MB} MB threshold for bf16 PersonaPlex-7B."
        )
    elif has_gpu and vram_mb >= MIN_MARGINAL_VRAM_MB:
        feasibility = "marginal_offload"
        reason = (
            f"NVIDIA GPU '{gpu_name}' has {vram_mb} MB VRAM (below recommended "
            f"{MIN_RECOMMENDED_VRAM_MB} MB); upstream --cpu-offload or quantization "
            "may work with reduced streaming latency."
        )
    else:
        feasibility = "infeasible"
        if has_gpu:
            reason = (
                f"NVIDIA GPU '{gpu_name}' has only {vram_mb} MB VRAM "
                f"(minimum practical threshold ~{MIN_MARGINAL_VRAM_MB} MB)."
            )
        else:
            reason = (
                f"No NVIDIA CUDA GPU detected (RAM: {ram_total_mb} MB total, "
                f"{ram_avail_mb} MB available). Real-time full-duplex PersonaPlex-7B "
                "inference is not feasible on this CPU-only host."
            )

    return HardwareAssessment(
        platform=sys.platform,
        python_version=py_ver,
        cpu_cores=cpu_cores,
        ram_total_mb=ram_total_mb,
        ram_available_mb=ram_avail_mb,
        nvidia_gpu_present=has_gpu,
        gpu_name=gpu_name,
        gpu_vram_mb=vram_mb,
        gpu_driver=driver,
        audio_devices_available=audio_ok,
        feasibility=feasibility,
        reason=reason,
    )


@dataclass(frozen=True)
class PersonaPlexConfig:
    """Validated, opt-in configuration for the local PersonaPlex provider."""

    enabled: bool = False
    endpoint: str = DEFAULT_LOOPBACK_ENDPOINT
    timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS
    max_audio_bytes: int = DEFAULT_MAX_AUDIO_BYTES
    max_duration_seconds: float = DEFAULT_MAX_DURATION_SECONDS
    max_concurrent_sessions: int = MAX_CONCURRENT_SESSIONS
    persist_audio: bool = False
    voice_prompt: str = ""
    persona_prompt: str = ""
    model_path: str = ""
    allow_cloud_fallback: bool = False

    def __post_init__(self) -> None:
        if self.allow_cloud_fallback:
            raise PersonaPlexPolicyError(
                "Cloud fallback is permanently disabled for PersonaPlex. "
                "Use Tom's local voice stack as fallback instead."
            )
        if self.persist_audio:
            raise PersonaPlexPolicyError(
                "Automatic audio persistence is disabled by policy in Phase 1."
            )
        validated_endpoint = validate_local_endpoint(self.endpoint)
        object.__setattr__(self, "endpoint", validated_endpoint)

        if not (MIN_TIMEOUT_SECONDS <= self.timeout_seconds <= MAX_TIMEOUT_SECONDS):
            raise PersonaPlexError(
                f"timeout_seconds must be between {MIN_TIMEOUT_SECONDS} "
                f"and {MAX_TIMEOUT_SECONDS}."
            )
        if not (1 <= self.max_audio_bytes <= MAX_ALLOWED_AUDIO_BYTES):
            raise PersonaPlexError(
                f"max_audio_bytes must be between 1 and {MAX_ALLOWED_AUDIO_BYTES}."
            )
        if not (1.0 <= self.max_duration_seconds <= MAX_ALLOWED_DURATION_SECONDS):
            raise PersonaPlexError(
                "max_duration_seconds must be between 1.0 "
                f"and {MAX_ALLOWED_DURATION_SECONDS}."
            )
        if self.max_concurrent_sessions != MAX_CONCURRENT_SESSIONS:
            raise PersonaPlexError(
                f"max_concurrent_sessions must be {MAX_CONCURRENT_SESSIONS} in Phase 1."
            )
        if self.voice_prompt and not _SAFE_VOICE_RE.match(self.voice_prompt):
            raise PersonaPlexError(
                "voice_prompt must be 1-128 characters matching [A-Za-z0-9._-]."
            )
        if len(self.persona_prompt) > MAX_PERSONA_PROMPT_CHARS:
            raise PersonaPlexError(
                "persona_prompt exceeds maximum length of "
                f"{MAX_PERSONA_PROMPT_CHARS} chars."
            )


class PersonaPlexAudioBuffer:
    """Thread-safe bounded audio buffer preventing unbounded RAM growth."""

    def __init__(self, max_bytes: int = DEFAULT_MAX_AUDIO_BYTES) -> None:
        if not (1 <= max_bytes <= MAX_ALLOWED_AUDIO_BYTES):
            raise PersonaPlexAudioError(
                f"max_bytes must be between 1 and {MAX_ALLOWED_AUDIO_BYTES}."
            )
        self._max_bytes = max_bytes
        self._buf = bytearray()
        self._lock = threading.Lock()

    @property
    def max_bytes(self) -> int:
        return self._max_bytes

    @property
    def size(self) -> int:
        with self._lock:
            return len(self._buf)

    def append(self, chunk: bytes) -> int:
        if not isinstance(chunk, (bytes, bytearray)):
            raise PersonaPlexAudioError("Audio chunk must be bytes.")
        if not chunk:
            return self.size
        with self._lock:
            if len(self._buf) + len(chunk) > self._max_bytes:
                raise PersonaPlexAudioError(
                    f"Audio buffer limit ({self._max_bytes} bytes) exceeded."
                )
            self._buf.extend(chunk)
            return len(self._buf)

    def drain(self) -> bytes:
        with self._lock:
            data = bytes(self._buf)
            self._buf.clear()
            return data

    def clear(self) -> None:
        with self._lock:
            self._buf.clear()


@dataclass(frozen=True)
class PersonaPlexStatus:
    """Multi-stage honest readiness report (never equates import with readiness)."""

    enabled: bool
    endpoint: str
    package_available: bool
    model_installed: bool
    model_loaded: bool
    audio_devices_available: bool
    endpoint_reachable: bool
    hardware_feasible: str
    inference_ready: bool
    license_notice: str
    cloud_fallback: bool = False
    fallback_recommendation: str = FALLBACK_VOICE_STACK
    upstream_commit: str = UPSTREAM_INSPECTED_COMMIT
    error: str = ""
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _check_moshi_package_available() -> bool:
    """Check if upstream ``moshi`` package is importable without importing torch."""
    import importlib.util

    return importlib.util.find_spec("moshi") is not None


def _check_model_installed(model_path: str) -> bool:
    """Check local model directory/file without triggering any download."""
    if not model_path or not model_path.strip():
        return False
    p = Path(model_path).expanduser()
    try:
        if p.is_symlink():
            return False
        if not p.exists():
            return False
        if p.is_file():
            return p.stat().st_size > 0
        # Non-empty directory containing non-symlink safetensors/bin weight files
        return any(
            not child.is_symlink()
            and child.is_file()
            and child.suffix in {".safetensors", ".pt", ".bin"}
            for child in p.iterdir()
        )
    except OSError:
        return False


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Refuse all HTTP redirects so a loopback server cannot redirect off-host."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):  # type: ignore[override]
        raise PersonaPlexPolicyError(
            f"PersonaPlex loopback probe refused HTTP {code} redirect."
        )


def _probe_loopback_endpoint(
    endpoint: str,
    timeout_seconds: float,
) -> Tuple[bool, bool, str]:
    """Probe a validated loopback PersonaPlex server without proxies or redirects.

    Returns ``(reachable, model_loaded, error_message)``.
    """
    validated = validate_local_endpoint(endpoint)
    http_url = validated
    if http_url.startswith("ws://"):
        http_url = "http://" + http_url[5:]
    elif http_url.startswith("wss://"):
        http_url = "https://" + http_url[6:]

    opener = urllib.request.build_opener(
        urllib.request.ProxyHandler({}),
        _NoRedirectHandler(),
    )
    req = urllib.request.Request(http_url, method="GET")
    try:
        with opener.open(req, timeout=timeout_seconds) as resp:
            body = resp.read(8192)
            loaded = False
            if body:
                try:
                    data = json.loads(body.decode("utf-8", errors="ignore"))
                    if isinstance(data, dict):
                        loaded = bool(data.get("model_loaded") or data.get("ready"))
                except Exception:
                    loaded = False
            return True, loaded, ""
    except urllib.error.HTTPError as exc:
        return True, False, f"Local PersonaPlex endpoint returned HTTP {exc.code}."
    except Exception:
        return False, False, "Local PersonaPlex server is unreachable."


class PersonaPlexProvider:
    """Optional, lazy-loaded local PersonaPlex adapter preserving Tom's boundaries."""

    provider_id = "personaplex"

    def __init__(
        self,
        config: Optional[PersonaPlexConfig] = None,
        *,
        boundary_guard: Optional[BoundaryGuard] = None,
        stripper: Optional[CredentialStripper] = None,
        hardware_probe: Optional[Callable[[], HardwareAssessment]] = None,
        endpoint_probe: Optional[Callable[[str, float], Tuple[bool, bool, str]]] = None,
    ) -> None:
        self._config = config or PersonaPlexConfig()
        self._boundary_guard = (
            boundary_guard
            if boundary_guard is not None
            else BoundaryGuard(mode="redact", enabled=True, require_scanners=True)
        )
        self._stripper = stripper or CredentialStripper()
        self._hardware_probe = hardware_probe or assess_hardware_feasibility
        self._endpoint_probe = endpoint_probe or _probe_loopback_endpoint
        self._session_semaphore = threading.BoundedSemaphore(MAX_CONCURRENT_SESSIONS)
        self._closed = False

    @property
    def config(self) -> PersonaPlexConfig:
        return self._config

    def sanitize_text(self, text: str, *, source: str = "personaplex") -> str:
        """Apply BoundaryGuard + CredentialStripper + path masking."""
        if not text:
            return ""
        scanned = self._boundary_guard.scan_outbound(
            str(text), destination=f"personaplex:{source}"
        )
        stripped = self._stripper.strip(scanned)
        return _mask_paths(stripped)

    def sanitize_transcript(self, transcript: str) -> str:
        """Frame untrusted speech transcripts safely before passing into Tom."""
        clean = self.sanitize_text(transcript, source="transcript")
        return wrap_untrusted_content(
            clean, source="personaplex_speech", data_type="transcript"
        )

    def check_status(self) -> PersonaPlexStatus:
        """Collect an honest multi-stage readiness report without side effects."""
        hw = self._hardware_probe()
        pkg_ok = _check_moshi_package_available()
        model_ok = _check_model_installed(self._config.model_path)
        reachable, model_loaded, probe_err = self._endpoint_probe(
            self._config.endpoint, self._config.timeout_seconds
        )
        inference_ready = (
            self._config.enabled
            and hw.feasibility != "infeasible"
            and reachable
            and model_loaded
            and hw.audio_devices_available
        )
        error = ""
        if not inference_ready:
            if hw.feasibility == "infeasible":
                error = hw.reason
            elif not reachable:
                error = probe_err or "Local PersonaPlex server is unreachable."
            elif not model_loaded:
                error = "Local PersonaPlex server responded, but model is not loaded."
            elif not hw.audio_devices_available:
                error = "No local audio capture/playback device detected."
            elif not self._config.enabled:
                error = (
                    "PersonaPlex is disabled by default; enable explicitly in config."
                )

        return PersonaPlexStatus(
            enabled=self._config.enabled,
            endpoint=self._config.endpoint,
            package_available=pkg_ok,
            model_installed=model_ok,
            model_loaded=model_loaded,
            audio_devices_available=hw.audio_devices_available,
            endpoint_reachable=reachable,
            hardware_feasible=hw.feasibility,
            inference_ready=inference_ready,
            license_notice=(
                f"Code: {UPSTREAM_CODE_LICENSE}. Weights ({UPSTREAM_MODEL_ID}): "
                f"{UPSTREAM_MODEL_LICENSE}. Manual acceptance on Hugging Face required."
            ),
            error=_mask_paths(self._stripper.strip(error)) if error else "",
            details={
                "cpu_cores": hw.cpu_cores,
                "ram_total_mb": hw.ram_total_mb,
                "ram_available_mb": hw.ram_available_mb,
                "nvidia_gpu_present": hw.nvidia_gpu_present,
                "gpu_name": hw.gpu_name,
                "gpu_vram_mb": hw.gpu_vram_mb,
            },
        )

    def acquire_session_slot(
        self,
        *,
        user_initiated: bool = False,
        cancel_event: Optional[threading.Event] = None,
    ) -> PersonaPlexAudioBuffer:
        """Acquire the single full-duplex session slot with strict safety checks.

        Never initiates microphone capture on its own and never falls back to cloud.
        """
        if self._closed:
            raise PersonaPlexError("PersonaPlexProvider has been closed.")
        if cancel_event is not None and cancel_event.is_set():
            raise PersonaPlexCancelledError(
                "PersonaPlex session cancelled before start."
            )
        if not user_initiated:
            raise PersonaPlexPolicyError(
                "PersonaPlex voice session requires explicit user initiation."
            )
        if not self._config.enabled:
            raise PersonaPlexPolicyError(
                "PersonaPlex is disabled by default. "
                "Enable it explicitly to start a session."
            )

        status = self.check_status()
        if status.hardware_feasible == "infeasible":
            raise PersonaPlexHardwareError(
                f"{status.error} Recommended fallback: {FALLBACK_VOICE_STACK}."
            )
        if not status.endpoint_reachable or not status.model_loaded:
            raise PersonaPlexDependencyError(
                f"{status.error} No cloud fallback configured; "
                f"use {FALLBACK_VOICE_STACK} instead."
            )
        if not status.audio_devices_available:
            raise PersonaPlexAudioError("Audio input/output devices are unavailable.")

        acquired = self._session_semaphore.acquire(blocking=False)
        if not acquired:
            raise PersonaPlexBusyError(
                "A PersonaPlex session is already active (max_concurrent_sessions=1)."
            )
        return PersonaPlexAudioBuffer(max_bytes=self._config.max_audio_bytes)

    def release_session_slot(
        self, buf: Optional[PersonaPlexAudioBuffer] = None
    ) -> None:
        """Clear audio buffer and release the session concurrency slot safely."""
        if buf is not None:
            buf.clear()
        try:
            self._session_semaphore.release()
        except ValueError:
            pass

    def close(self) -> None:
        """Release provider resources."""
        self._closed = True


__all__ = [
    "DEFAULT_LOOPBACK_ENDPOINT",
    "DEFAULT_MAX_AUDIO_BYTES",
    "DEFAULT_MAX_DURATION_SECONDS",
    "DEFAULT_TIMEOUT_SECONDS",
    "FALLBACK_VOICE_STACK",
    "HardwareAssessment",
    "MAX_ALLOWED_AUDIO_BYTES",
    "MAX_ALLOWED_DURATION_SECONDS",
    "MAX_CONCURRENT_SESSIONS",
    "MAX_PERSONA_PROMPT_CHARS",
    "MAX_VOICE_PROMPT_CHARS",
    "PersonaPlexAudioBuffer",
    "PersonaPlexAudioError",
    "PersonaPlexBusyError",
    "PersonaPlexCancelledError",
    "PersonaPlexConfig",
    "PersonaPlexDependencyError",
    "PersonaPlexError",
    "PersonaPlexHardwareError",
    "PersonaPlexPolicyError",
    "PersonaPlexProvider",
    "PersonaPlexStatus",
    "UPSTREAM_CODE_LICENSE",
    "UPSTREAM_INSPECTED_COMMIT",
    "UPSTREAM_MODEL_ID",
    "UPSTREAM_MODEL_LICENSE",
    "UPSTREAM_REPO_URL",
    "assess_hardware_feasibility",
    "validate_local_endpoint",
]
