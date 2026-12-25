"""BoundaryGuard — scans content at device exit points.

Wraps SecretScanner and PIIScanner to redact, warn, or block
secrets and PII before data leaves the device via cloud engines
or external tool calls.
"""

from __future__ import annotations

import logging
from dataclasses import replace
from typing import TYPE_CHECKING, List, Optional

from openjarvis.core.types import ToolCall
from openjarvis.security._stubs import BaseScanner
from openjarvis.security.types import ScanFinding, ScanResult, ThreatLevel

if TYPE_CHECKING:
    from openjarvis.core.events import EventBus

logger = logging.getLogger(__name__)


class SecurityBlockError(Exception):
    """Raised when mode='block' and secrets/PII are detected."""


class _PythonCredentialFallbackScanner(BaseScanner):
    """Pure-Python credential scanner fallback when Rust scanners are absent."""

    scanner_id = "python_credential_fallback"

    def __init__(self) -> None:
        from openjarvis.security.credential_stripper import CredentialStripper

        self._stripper = CredentialStripper()

    def scan(self, text: str) -> ScanResult:
        from openjarvis.security.credential_stripper import detect_credential

        label = detect_credential(text)
        if label is None:
            return ScanResult(findings=[])
        return ScanResult(
            findings=[
                ScanFinding(
                    pattern_name=label,
                    matched_text="[REDACTED]",
                    threat_level=ThreatLevel.HIGH,
                    start=0,
                    end=0,
                    description="Detected by pure-Python credential fallback",
                )
            ]
        )

    def redact(self, text: str) -> str:
        return self._stripper.strip(text)


class BoundaryGuard:
    """Scans outbound content for secrets and PII at device boundaries.

    Parameters
    ----------
    mode:
        Action on findings: ``"redact"`` replaces matches,
        ``"warn"`` logs but passes through, ``"block"`` raises.
    enabled:
        Master switch. When ``False``, all content passes through.
    bus:
        Optional event bus for publishing SECURITY_ALERT events.
    scanners:
        Custom scanners. Defaults to SecretScanner + PIIScanner.
    require_scanners:
        When ``True`` and ``enabled`` is ``True``, fail closed with
        ``RuntimeError`` if no scanners are available.
    """

    def __init__(
        self,
        mode: str = "redact",
        *,
        enabled: bool = True,
        bus: Optional["EventBus"] = None,
        scanners: Optional[List["BaseScanner"]] = None,
        require_scanners: bool = False,
    ) -> None:
        self._mode = mode
        self._enabled = enabled
        self._bus = bus
        self._require_scanners = require_scanners
        if scanners is not None:
            self._scanners = scanners
        else:
            self._scanners = self._default_scanners(
                allow_python_fallback=not require_scanners
            )
        if self._enabled and self._require_scanners and not self._scanners:
            raise RuntimeError(
                "BoundaryGuard requires active scanners when require_scanners=True"
            )

    @staticmethod
    def _default_scanners(
        *, allow_python_fallback: bool = True
    ) -> List["BaseScanner"]:
        try:
            from openjarvis.security.scanner import PIIScanner, SecretScanner

            return [SecretScanner(), PIIScanner()]
        except (ImportError, Exception) as exc:
            if not allow_python_fallback:
                logger.error(
                    "Required Rust-backed scanners unavailable (%s); failing closed.",
                    exc,
                )
                return []
            logger.warning(
                "Rust-backed scanners unavailable (%s); "
                "using pure-Python credential fallback scanner.",
                exc,
            )
            try:
                return [_PythonCredentialFallbackScanner()]
            except Exception as fb_exc:
                logger.error(
                    "Pure-Python fallback scanner initialization failed: %s",
                    fb_exc,
                )
                return []

    def scan_outbound(self, content: str, destination: str) -> str:
        """Scan text before it leaves the device.

        Returns redacted text in ``"redact"`` mode, original text in
        ``"warn"`` mode, or raises ``SecurityBlockError`` in ``"block"``
        mode when findings are detected.
        """
        if not self._enabled or not content:
            return content
        if self._require_scanners and not self._scanners:
            raise RuntimeError(
                "BoundaryGuard cannot scan without active scanners"
            )

        finding_count = 0
        redacted = content
        for scanner in self._scanners:
            result = scanner.scan(content)
            if result.findings:
                finding_count += len(result.findings)
                if self._mode == "redact":
                    redacted = scanner.redact(redacted)

        if finding_count > 0:
            self._emit_alert(destination, len(content), finding_count)
            if self._mode == "block":
                raise SecurityBlockError(
                    f"Secrets/PII detected in outbound content to {destination}"
                )
            if self._mode == "warn":
                logger.warning(
                    "Secrets/PII detected in outbound content to %s", destination
                )
                return content
            return redacted

        return content

    def check_outbound(self, tool_call: ToolCall) -> ToolCall:
        """Scan tool call arguments before execution.

        Returns a new ToolCall with redacted arguments if needed.
        """
        if not self._enabled or not tool_call.arguments:
            return tool_call

        redacted_args = self.scan_outbound(
            tool_call.arguments, destination=f"tool:{tool_call.name}"
        )
        if redacted_args != tool_call.arguments:
            return replace(tool_call, arguments=redacted_args)
        return tool_call

    def _emit_alert(
        self, destination: str, content_length: int, finding_count: int
    ) -> None:
        if self._bus is None:
            return
        try:
            from openjarvis.core.events import EventType

            self._bus.publish(
                EventType.SECURITY_ALERT,
                {
                    "source": "boundary_guard",
                    "destination": destination,
                    "mode": self._mode,
                    "content_length": content_length,
                    "finding_count": finding_count,
                },
            )
        except Exception:
            logger.debug("Failed to emit security alert event", exc_info=True)
