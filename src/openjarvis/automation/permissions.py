"""Permission and confirmation system for Tom's local automation.

Provides a disciplined three-tier action authorization model:
- READ_ONLY: Safe inspect actions, executes automatically.
- REVERSIBLE: Ordinary state changes, safe by default with logging.
- DESTRUCTIVE: Irreversible, destructive, or privileged actions,
  STRICTLY requiring explicit user confirmation before proceeding.

Integrates with ApprovalStore for action-bound approvals, unique action IDs,
cryptographic/parameter fingerprints, and TTL expiration to prevent replay
attacks and unconfirmed destructive execution.
"""

from __future__ import annotations

import hashlib
import hmac
import inspect
import json
import logging
import re
import secrets
import sys
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from enum import Enum
from typing import Any, Callable, Dict, Optional, Union

from openjarvis.security.root_check import ensure_non_root
from openjarvis.tools.approval_store import (
    ApprovalStore,
    STATUS_APPROVED,
    STATUS_DENIED,
    STATUS_EXECUTED,
    STATUS_EXPIRED,
    STATUS_PENDING,
    TIER_HIGH,
    TIER_LOW,
    TIER_MEDIUM,
    TIER_TRIVIAL,
)

logger = logging.getLogger(__name__)


class ActionTier(str, Enum):
    """Classification of action risk."""

    READ_ONLY = "read_only"
    REVERSIBLE = "reversible"
    DESTRUCTIVE = "destructive"


class ActionType(str, Enum):
    """Catalog of supported automation actions."""

    FILE_READ = "file_read"
    FILE_LIST = "file_list"
    FILE_WRITE = "file_write"
    DIR_CREATE = "dir_create"
    FILE_MOVE = "file_move"
    FILE_DELETE = "file_delete"
    COMMAND_EXEC = "command_exec"
    TASK_CREATE = "task_create"
    TASK_UPDATE = "task_update"
    TASK_EXEC = "task_exec"
    TASK_CANCEL = "task_cancel"
    TASK_DELETE = "task_delete"
    REMINDER_CREATE = "reminder_create"
    REMINDER_CANCEL = "reminder_cancel"
    SCREEN_CAPTURE = "screen_capture"
    CAMERA_CAPTURE = "camera_capture"


class InteractiveConfirmationSource(str, Enum):
    """Enumeration of authorized interactive human input channels."""

    CLI_INTERACTIVE = "cli_interactive"
    VOICE_INTERACTIVE = "voice_interactive"


@dataclass(frozen=True, slots=True)
class HumanInteractiveToken:
    """Cryptographically sealed, single-use capability token proving human affirmative consent.

    Guarantees:
    - Issued exclusively by verified interactive human-input boundaries (terminal or microphone).
    - Bound to action_type, target, action_id, and expiration.
    - Protected by HMAC-SHA256 signature against forging or tampering.
    - Single-use consumption enforces replay protection.
    """

    token_id: str
    action_type: str
    target: str
    action_id: str
    expires_at: str
    source: str
    signature: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "token_id": self.token_id,
            "action_type": self.action_type,
            "target": self.target,
            "action_id": self.action_id,
            "expires_at": self.expires_at,
            "source": self.source,
        }


@dataclass(frozen=True)
class InteractiveConfirmationCapability:
    """An action-bound capability produced exclusively by an interactive human confirmation flow.

    Guarantees:
    - Issued strictly by a verified interactive boundary (authenticated CLI terminal or active voice session).
    - Cryptographically bound to action_type, exact target, pending action_id, session_id, and short TTL.
    - Single-use: cannot be replayed, transferred, or reused.
    - Verified affirmative: cannot represent denials, ambiguous replies, or bare booleans.
    """

    capability_id: str
    source: InteractiveConfirmationSource
    action_id: str
    action_type: str
    target: str
    session_id: str
    created_at: str
    expires_at: str
    affirmative: bool
    signature: str


@dataclass(frozen=True)
class CLIConfirmationCapability(InteractiveConfirmationCapability):
    """Capability produced exclusively by an interactive TTY CLI confirmation prompt."""

    pass


@dataclass(frozen=True)
class VoiceConfirmationCapability(InteractiveConfirmationCapability):
    """Capability produced exclusively by an authentic continuous voice session confirmation."""

    transcript: str = ""
    challenge_nonce: str = ""


@dataclass(slots=True)
class PermissionDecision:
    """Outcome of permission evaluation."""

    allowed: bool
    tier: ActionTier
    needs_confirmation: bool
    action_type: ActionType
    target: str
    explanation: str
    reason: str = ""
    action_id: str = ""
    fingerprint: str = ""
    expires_at: str = ""
    details: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "allowed": self.allowed,
            "tier": self.tier.value,
            "needs_confirmation": self.needs_confirmation,
            "action_type": self.action_type.value,
            "target": self.target,
            "explanation": self.explanation,
            "reason": self.reason,
            "action_id": self.action_id,
            "fingerprint": self.fingerprint,
            "expires_at": self.expires_at,
            "details": self.details,
        }


class PermissionManager:
    """Evaluates automation permissions and enforces action-bound human confirmation gates."""

    def __init__(
        self,
        require_confirmation_for_destructive: bool = True,
        approval_store: Optional[ApprovalStore] = None,
        ttl_seconds: int = 120,
    ) -> None:
        ensure_non_root("PermissionManager")
        self.require_confirmation_for_destructive = require_confirmation_for_destructive
        self.approval_store = approval_store or ApprovalStore()
        self.ttl_seconds = max(1, int(ttl_seconds))
        self._token_secret: bytes = secrets.token_bytes(32)
        self._active_tokens: Dict[str, HumanInteractiveToken] = {}
        self._consumed_tokens: set[str] = set()
        self._registered_cli_sessions: Dict[str, bytes] = {}
        self._registered_voice_sessions: Dict[str, tuple[Any, bytes]] = {}
        self._consumed_capabilities: set[str] = set()

    def _sign_token(
        self,
        token_id: str,
        action_type: str,
        target: str,
        action_id: str,
        expires_at: str,
        source: str,
    ) -> str:
        """Compute HMAC-SHA256 signature for token fields."""
        raw = f"{token_id}:{action_type}:{target}:{action_id}:{expires_at}:{source}".encode("utf-8")
        return hmac.new(self._token_secret, raw, hashlib.sha256).hexdigest()

    def _sign_cli_capability(
        self,
        capability_id: str,
        session_id: str,
        action_id: str,
        action_type: str,
        target: str,
        expires_at: str,
        affirmative: bool,
        secret: bytes,
    ) -> str:
        """Compute HMAC-SHA256 signature for CLI capability fields."""
        raw = f"{capability_id}:{session_id}:{action_id}:{action_type}:{target}:{expires_at}:{affirmative}".encode("utf-8")
        return hmac.new(secret, raw, hashlib.sha256).hexdigest()

    def issue_interactive_token(
        self,
        capability: Union[CLIConfirmationCapability, VoiceConfirmationCapability, InteractiveConfirmationCapability],
        ttl_seconds: int = 60,
    ) -> HumanInteractiveToken:
        """Issue a cryptographically signed, single-use human interactive consent token.

        Guarantees:
        - Requires a verified, unconsumed InteractiveConfirmationCapability produced by
          a genuine interactive boundary (CLI terminal or active voice session).
        - Direct invocation with bare strings, enums, or forged capabilities is strictly rejected.
        - Cryptographically bound to action_type, exact target, pending action_id in ApprovalStore,
          session_id, and short TTL.
        - Single-use consumption prevents replay attacks.
        """
        if not isinstance(capability, InteractiveConfirmationCapability):
            raise PermissionError(
                f"Cannot mint token: invalid capability type '{type(capability).__name__}'. "
                f"An authentic InteractiveConfirmationCapability is strictly required."
            )

        if not capability.affirmative:
            raise PermissionError("Cannot mint token: confirmation capability does not indicate affirmative human consent.")

        # 1. Replay prevention for capabilities
        if capability.capability_id in self._consumed_capabilities:
            raise PermissionError(
                f"Cannot mint token: capability '{capability.capability_id}' has already been consumed (replay attack)."
            )

        # 2. Expiry check for capability
        now_iso = datetime.now(timezone.utc).isoformat()
        if now_iso >= capability.expires_at:
            raise PermissionError(
                f"Cannot mint token: capability '{capability.capability_id}' expired at {capability.expires_at}."
            )

        # 3. Action existence and status check in ApprovalStore
        act = self.approval_store.get_action(capability.action_id)
        if not act:
            raise PermissionError(f"Cannot mint token: Action ID '{capability.action_id}' not found in ApprovalStore.")
        if act.status != STATUS_PENDING:
            raise PermissionError(f"Cannot mint token: Action '{capability.action_id}' is in status '{act.status}', not pending.")
        if act.action_type != capability.action_type:
            raise PermissionError(
                f"Cannot mint token: Action type mismatch ('{act.action_type}' != '{capability.action_type}')."
            )

        act_payload = act.payload if isinstance(act.payload, dict) else {}
        stored_target = str(act_payload.get("target", "screen"))
        if stored_target != capability.target:
            raise PermissionError(
                f"Cannot mint token: Target mismatch ('{stored_target}' != '{capability.target}')."
            )

        # 4. Cryptographic provenance verification of capability
        if capability.source == InteractiveConfirmationSource.CLI_INTERACTIVE:
            cli_secret = self._registered_cli_sessions.get(capability.session_id)
            if not cli_secret:
                raise PermissionError(
                    f"Cannot mint token: unknown or unregistered CLI session '{capability.session_id}'."
                )
            expected_sig = self._sign_cli_capability(
                capability.capability_id,
                capability.session_id,
                capability.action_id,
                capability.action_type,
                capability.target,
                capability.expires_at,
                capability.affirmative,
                cli_secret,
            )
            if not hmac.compare_digest(capability.signature, expected_sig):
                raise PermissionError("Cannot mint token: CLI capability failed cryptographic signature verification.")

        elif capability.source == InteractiveConfirmationSource.VOICE_INTERACTIVE:
            voice_info = self._registered_voice_sessions.get(capability.session_id)
            if not voice_info:
                raise PermissionError(
                    f"Cannot mint token: unknown or unregistered Voice session '{capability.session_id}'."
                )
            voice_session, pairing_key = voice_info
            if hasattr(voice_session, "is_valid") and not voice_session.is_valid():
                raise PermissionError("Cannot mint token: bound voice session is inactive or expired.")

            transcript = getattr(capability, "transcript", "")
            from openjarvis.speech.state_machine import is_unambiguous_affirmative

            if not is_unambiguous_affirmative(transcript):
                raise PermissionError(
                    f"Cannot mint token: voice capability transcript '{transcript}' is not an unambiguous affirmative consent."
                )

            challenge_nonce = getattr(capability, "challenge_nonce", "")
            raw = f"{capability.capability_id}:{capability.session_id}:{capability.action_id}:{capability.action_type}:{capability.target}:{challenge_nonce}:{capability.expires_at}:{True}:{transcript}".encode("utf-8")
            expected_sig = hmac.new(pairing_key, raw, hashlib.sha256).hexdigest()
            if not hmac.compare_digest(capability.signature, expected_sig):
                raise PermissionError("Cannot mint token: Voice capability failed cryptographic signature verification.")
        else:
            raise PermissionError(f"Cannot mint token: unsupported capability source '{capability.source}'.")

        # Mark capability as consumed (single-use)
        self._consumed_capabilities.add(capability.capability_id)

        # 5. Mint HumanInteractiveToken
        token_id = secrets.token_hex(16)
        now = datetime.now(timezone.utc)
        token_expires_at = (now + timedelta(seconds=max(1, int(ttl_seconds)))).isoformat()
        src_str = capability.source.value if isinstance(capability.source, InteractiveConfirmationSource) else str(capability.source)
        sig = self._sign_token(token_id, capability.action_type, capability.target, capability.action_id, token_expires_at, src_str)

        token = HumanInteractiveToken(
            token_id=token_id,
            action_type=capability.action_type,
            target=capability.target,
            action_id=capability.action_id,
            expires_at=token_expires_at,
            source=src_str,
            signature=sig,
        )
        self._active_tokens[token_id] = token
        return token

    def _mint_interactive_token(
        self,
        capability: Any,
        ttl_seconds: int = 60,
    ) -> HumanInteractiveToken:
        """Alias to issue_interactive_token enforcing identical capability requirements."""
        return self.issue_interactive_token(capability=capability, ttl_seconds=ttl_seconds)

    def verify_and_consume_token(
        self,
        token: Any,
        expected_action_type: Union[ActionType, str],
        expected_target: str,
        expected_action_id: str,
    ) -> bool:
        """Verify signature, bindings, and expiration, and consume the token for single-use."""
        if not isinstance(token, HumanInteractiveToken):
            logger.warning("Token verification failed: not a HumanInteractiveToken (got %s).", type(token).__name__)
            return False

        exp_act_type = expected_action_type.value if isinstance(expected_action_type, ActionType) else str(expected_action_type)

        # 1. Replay check
        if token.token_id in self._consumed_tokens:
            logger.warning("Replay attack detected: token %s has already been consumed.", token.token_id)
            return False

        # 2. Cryptographic signature check
        expected_sig = self._sign_token(
            token.token_id,
            token.action_type,
            token.target,
            token.action_id,
            token.expires_at,
            token.source,
        )
        if not hmac.compare_digest(token.signature, expected_sig):
            logger.warning("Token %s failed cryptographic signature verification.", token.token_id)
            return False

        # 3. Action type binding check
        if token.action_type != exp_act_type:
            logger.warning(
                "Token %s action_type mismatch: expected '%s', got '%s'.",
                token.token_id,
                exp_act_type,
                token.action_type,
            )
            return False

        # 4. Target binding check
        if token.target != expected_target:
            logger.warning(
                "Token %s target mismatch: expected '%s', got '%s'.",
                token.token_id,
                expected_target,
                token.target,
            )
            return False

        # 5. Action ID binding check
        if token.action_id != expected_action_id:
            logger.warning(
                "Token %s action_id mismatch: expected '%s', got '%s'.",
                token.token_id,
                expected_action_id,
                token.action_id,
            )
            return False

        # 6. Expiry check
        now_iso = datetime.now(timezone.utc).isoformat()
        if now_iso >= token.expires_at:
            logger.warning("Token %s has expired at %s (current time: %s).", token.token_id, token.expires_at, now_iso)
            return False

        # 7. Consume token (single-use)
        self._active_tokens.pop(token.token_id, None)
        self._consumed_tokens.add(token.token_id)
        logger.info(
            "HumanInteractiveToken %s successfully verified and consumed for action %s.",
            token.token_id,
            expected_action_id,
        )
        return True

    def create_cli_confirmation_callback(
        self,
    ) -> Callable[..., Union[bool, HumanInteractiveToken]]:
        """Create a trusted CLI confirmation callback that issues a HumanInteractiveToken upon affirmative human response.

        Guarantees:
        - No arbitrary confirm_fn injection: user confirmation is prompted exclusively via click.confirm.
        - Interactive TTY enforcement: standard input must be an interactive TTY (sys.stdin.isatty()).
          Background processes, daemons, cron jobs, and unattended scripts fail closed immediately.
        - Token minting occurs if and only if affirmative consent is received from the interactive terminal.
        """
        cli_session_id = secrets.token_hex(16)
        cli_session_secret = secrets.token_bytes(32)
        self._registered_cli_sessions[cli_session_id] = cli_session_secret

        def _cli_confirm(prompt: str, action_id: Optional[str] = None) -> Union[bool, HumanInteractiveToken]:
            # Enforce genuine interactive terminal
            if not (hasattr(sys.stdin, "isatty") and sys.stdin.isatty()):
                logger.warning(
                    "CLI confirmation denied: standard input is not an interactive TTY (isatty=False). "
                    "Unattended execution cannot mint human tokens."
                )
                return False

            try:
                import click
                approved = bool(click.confirm(prompt, default=False))
            except Exception as exc:
                logger.warning("Click interactive confirmation failed: %s", exc)
                approved = False

            if not approved or not action_id:
                return False

            act = self.approval_store.get_action(action_id)
            if not act or act.status != STATUS_PENDING:
                return False

            act_payload = act.payload if isinstance(act.payload, dict) else {}
            target = str(act_payload.get("target", "screen"))

            cap_id = secrets.token_hex(16)
            now = datetime.now(timezone.utc)
            expires_at = (now + timedelta(seconds=30)).isoformat()
            sig = self._sign_cli_capability(
                capability_id=cap_id,
                session_id=cli_session_id,
                action_id=action_id,
                action_type=act.action_type,
                target=target,
                expires_at=expires_at,
                affirmative=True,
                secret=cli_session_secret,
            )

            cap = CLIConfirmationCapability(
                capability_id=cap_id,
                source=InteractiveConfirmationSource.CLI_INTERACTIVE,
                action_id=action_id,
                action_type=act.action_type,
                target=target,
                session_id=cli_session_id,
                created_at=now.isoformat(),
                expires_at=expires_at,
                affirmative=True,
                signature=sig,
            )

            try:
                return self.issue_interactive_token(capability=cap)
            except PermissionError as perr:
                logger.warning("Failed to mint CLI interactive token: %s", perr)
                return False

        return _cli_confirm

    def create_voice_confirmation_callback(
        self,
        voice_state_machine: Optional[Any] = None,
    ) -> Callable[..., Union[bool, HumanInteractiveToken]]:
        """Create a trusted voice confirmation callback that issues a HumanInteractiveToken upon affirmative human spoken response.

        Guarantees:
        - Replaces duck-typing with an enforceable, paired VoiceSession capability provider.
        - Operates exclusively through an active, valid ContinuousVoiceStateMachine instance.
        - Captures spoken reply through microphone and Whisper STT in CONFIRM_LISTEN state.
        - Issues an authenticated VoiceConfirmationCapability bound to action, target, session, and short TTL.
        """
        def _voice_deny(prompt: str, action_id: Optional[str] = None) -> Union[bool, HumanInteractiveToken]:
            logger.warning("Voice confirmation denied: no active, valid VoiceSession capability provider.")
            return False

        if voice_state_machine is None:
            return _voice_deny

        voice_session = getattr(voice_state_machine, "voice_session", None) or getattr(
            voice_state_machine, "get_voice_session", lambda: None
        )()
        if voice_session is None or not hasattr(voice_session, "is_valid") or not voice_session.is_valid():
            logger.warning("Voice confirmation denied: provided object does not possess an active VoiceSession.")
            return _voice_deny

        pairing_key = secrets.token_bytes(32)
        self._registered_voice_sessions[voice_session.session_id] = (voice_session, pairing_key)

        def _voice_confirm(prompt: str, action_id: Optional[str] = None) -> Union[bool, HumanInteractiveToken]:
            if not action_id:
                logger.warning("Voice confirmation denied: no action_id provided to confirm.")
                return False

            if not voice_session.is_valid():
                logger.warning("Voice confirmation denied: voice session is inactive or expired.")
                return False

            act = self.approval_store.get_action(action_id)
            if not act or act.status != STATUS_PENDING:
                logger.warning("Voice confirmation denied: Action %s not found or not in pending status.", action_id)
                return False

            act_payload = act.payload if isinstance(act.payload, dict) else {}
            target = str(act_payload.get("target", "screen"))

            # Validate caller-supplied prompt against trusted action metadata to prevent misleading prompts
            action_type_str = act.action_type.lower()
            action_words = set(action_type_str.replace("_", " ").split())
            action_synonyms = {
                "camera_capture": {"camera", "webcam", "photo", "snapshot", "video", "frame"},
                "screen_capture": {"screen", "display", "desktop", "monitor", "screenshot"},
                "file_delete": {"delete", "remove", "unlink", "file"},
                "command_exec": {"command", "terminal", "exec", "shell", "run"},
                "task_delete": {"delete", "task"},
            }
            expected_keywords = action_synonyms.get(action_type_str, action_words)

            action_human = act.action_type.replace("_", " ")
            trusted_prompt = f"Boss, I need your confirmation: {act.description or action_human} on target '{target}'. Do you authorize this?"

            if prompt is not None and str(prompt).strip():
                prompt_str = str(prompt).strip()
                prompt_lower = prompt_str.lower()
                prompt_clean = re.sub(r"[^\w\s]", " ", prompt_lower)
                prompt_tokens = set(prompt_clean.split())

                # 1. Reject generic / misleading prompts that lack the action descriptor
                if not any(kw in prompt_lower for kw in expected_keywords):
                    logger.warning(
                        "Voice confirmation denied: caller-supplied prompt '%s' is misleading or fails to describe pending action '%s' on target '%s'.",
                        prompt_str,
                        act.action_type,
                        target,
                    )
                    return False

                # 2. Reject mismatched / contradictory prompts
                contradictions_map = {
                    "camera_capture": {"delete", "remove", "terminal", "command", "task", "screen", "display", "desktop"},
                    "screen_capture": {"delete", "remove", "terminal", "command", "task", "camera", "webcam"},
                    "file_delete": {"camera", "webcam", "screen", "display", "desktop"},
                }
                contradictory_words = contradictions_map.get(action_type_str, set())
                if any(cw in prompt_tokens for cw in contradictory_words):
                    logger.warning(
                        "Voice confirmation denied: caller-supplied prompt '%s' is contradictory/mismatched for pending action '%s'.",
                        prompt_str,
                        act.action_type,
                    )
                    return False

                if target.lower() in prompt_lower and any(kw in prompt_lower for kw in expected_keywords):
                    spoken_prompt = prompt_str
                else:
                    spoken_prompt = trusted_prompt
            else:
                spoken_prompt = trusted_prompt

            # Generate fresh, single-use challenge nonce bound to pending action and target
            challenge_nonce = secrets.token_hex(16)

            # Local single-use signer closure bound to pairing_key inside PermissionManager
            def _signer(verified_transcript: str) -> VoiceConfirmationCapability:
                now = datetime.now(timezone.utc)
                cap_id = secrets.token_hex(16)
                expires_at = (now + timedelta(seconds=30)).isoformat()
                raw = f"{cap_id}:{voice_session.session_id}:{action_id}:{act.action_type}:{target}:{challenge_nonce}:{expires_at}:{True}:{verified_transcript}".encode("utf-8")
                sig = hmac.new(pairing_key, raw, hashlib.sha256).hexdigest()
                return VoiceConfirmationCapability(
                    capability_id=cap_id,
                    source=InteractiveConfirmationSource.VOICE_INTERACTIVE,
                    action_id=action_id,
                    action_type=act.action_type,
                    target=target,
                    session_id=voice_session.session_id,
                    created_at=now.isoformat(),
                    expires_at=expires_at,
                    affirmative=True,
                    signature=sig,
                    transcript=verified_transcript,
                    challenge_nonce=challenge_nonce,
                )

            # Atomic live confirmation through the state machine
            if not hasattr(voice_state_machine, "confirm_voice_action"):
                logger.warning("Voice confirmation denied: voice_state_machine does not support atomic confirm_voice_action.")
                return False

            try:
                cap = voice_state_machine.confirm_voice_action(
                    prompt_text=spoken_prompt,
                    action_id=action_id,
                    action_type=act.action_type,
                    target=target,
                    challenge_nonce=challenge_nonce,
                    signer=_signer,
                    ttl_seconds=30,
                )
            except Exception as exc:
                logger.warning("Atomic voice confirmation failed: %s", exc)
                return False

            if not cap:
                return False

            try:
                return self.issue_interactive_token(capability=cap)
            except PermissionError as perr:
                logger.warning("Failed to mint voice interactive token: %s", perr)
                return False

        return _voice_confirm

    def _compute_fingerprint(self, action_type: ActionType, target: str, details: Optional[Dict[str, Any]]) -> str:
        payload_repr = json.dumps(details or {}, sort_keys=True)
        h = hashlib.sha256(f"{action_type.value}:{target}:{payload_repr}".encode("utf-8")).hexdigest()[:16]
        return f"{action_type.value}:{h}"

    def evaluate(
        self,
        action_type: ActionType,
        target: str,
        details: Optional[Dict[str, Any]] = None,
    ) -> PermissionDecision:
        """Evaluate an action and determine required confirmation tier."""
        details = details or {}
        target_str = str(target)

        # 1. READ_ONLY actions
        if action_type in (ActionType.FILE_READ, ActionType.FILE_LIST):
            return PermissionDecision(
                allowed=True,
                tier=ActionTier.READ_ONLY,
                needs_confirmation=False,
                action_type=action_type,
                target=target_str,
                explanation=f"Read contents or inspect '{target_str}'.",
                reason="Read-only action permitted automatically.",
            )

        # 2. REVERSIBLE actions
        if action_type in (
            ActionType.DIR_CREATE,
            ActionType.TASK_CREATE,
            ActionType.TASK_UPDATE,
            ActionType.REMINDER_CREATE,
            ActionType.REMINDER_CANCEL,
        ):
            return PermissionDecision(
                allowed=True,
                tier=ActionTier.REVERSIBLE,
                needs_confirmation=False,
                action_type=action_type,
                target=target_str,
                explanation=f"Perform reversible operation on '{target_str}'.",
                reason="Ordinary reversible action permitted.",
            )

        # File write: reversible if creating new file, but DESTRUCTIVE if overwriting existing file
        if action_type == ActionType.FILE_WRITE:
            is_overwrite = bool(details.get("overwrite", False))
            target_exists = bool(details.get("target_exists", False))
            if is_overwrite and target_exists:
                return self._build_destructive_decision(
                    action_type=action_type,
                    target=target_str,
                    explanation=f"Overwrite existing file '{target_str}'.",
                    reason="Overwriting existing files can lose data.",
                    details=details,
                )
            return PermissionDecision(
                allowed=True,
                tier=ActionTier.REVERSIBLE,
                needs_confirmation=False,
                action_type=action_type,
                target=target_str,
                explanation=f"Write content to '{target_str}'.",
                reason="Safe file creation/append permitted.",
            )

        # File move: destructive if overwriting destination
        if action_type == ActionType.FILE_MOVE:
            dst_exists = bool(details.get("dst_exists", False))
            if dst_exists:
                return self._build_destructive_decision(
                    action_type=action_type,
                    target=target_str,
                    explanation=f"Move to destination '{target_str}' replacing existing file.",
                    reason="Destination file will be overwritten.",
                    details=details,
                )
            return PermissionDecision(
                allowed=True,
                tier=ActionTier.REVERSIBLE,
                needs_confirmation=False,
                action_type=action_type,
                target=target_str,
                explanation=f"Move '{target_str}'.",
                reason="Safe file move permitted.",
            )

        # 3. DESTRUCTIVE actions
        if action_type in (ActionType.FILE_DELETE, ActionType.TASK_DELETE):
            return self._build_destructive_decision(
                action_type=action_type,
                target=target_str,
                explanation=f"Permanently delete '{target_str}'.",
                reason="Deletion is irreversible.",
                details=details,
            )

        # Terminal command execution:
        if action_type == ActionType.COMMAND_EXEC:
            is_destructive = bool(details.get("is_destructive", False))
            cmd_preview = details.get("command", target_str)
            if is_destructive:
                return self._build_destructive_decision(
                    action_type=action_type,
                    target=target_str,
                    explanation=f"Execute potentially destructive command: '{cmd_preview}'.",
                    reason="Command modifies system or repository state destructively.",
                    details=details,
                )
            return PermissionDecision(
                allowed=True,
                tier=ActionTier.REVERSIBLE,
                needs_confirmation=False,
                action_type=action_type,
                target=target_str,
                explanation=f"Execute command: '{cmd_preview}'.",
                reason="Safe allowed command execution.",
            )

        # Task execution:
        if action_type == ActionType.TASK_EXEC:
            is_destructive = bool(details.get("is_destructive", False))
            if is_destructive:
                return self._build_destructive_decision(
                    action_type=action_type,
                    target=target_str,
                    explanation=f"Execute task '{target_str}' with destructive actions.",
                    reason="Task contains destructive operations.",
                    details=details,
                )
            return PermissionDecision(
                allowed=True,
                tier=ActionTier.REVERSIBLE,
                needs_confirmation=False,
                action_type=action_type,
                target=target_str,
                explanation=f"Execute task '{target_str}'.",
                reason="Task execution permitted.",
            )

        if action_type == ActionType.TASK_CANCEL:
            return PermissionDecision(
                allowed=True,
                tier=ActionTier.REVERSIBLE,
                needs_confirmation=False,
                action_type=action_type,
                target=target_str,
                explanation=f"Cancel task '{target_str}'.",
                reason="Task cancellation is reversible.",
            )

        # Camera capture: STRICTLY requires explicit affirmative user confirmation
        if action_type == ActionType.CAMERA_CAPTURE:
            return self._build_destructive_decision(
                action_type=action_type,
                target=target_str,
                explanation="Capture single camera frame via local video device.",
                reason="Camera access requires separate explicit affirmative user confirmation.",
                details=details,
            )

        # Screen capture: STRICTLY requires explicit affirmative user confirmation
        if action_type == ActionType.SCREEN_CAPTURE:
            return self._build_destructive_decision(
                action_type=action_type,
                target=target_str,
                explanation="Capture primary display screenshot.",
                reason="Screen capture requires explicit affirmative user confirmation.",
                details=details,
            )

        # Default fallback: denied
        return PermissionDecision(
            allowed=False,
            tier=ActionTier.DESTRUCTIVE,
            needs_confirmation=True,
            action_type=action_type,
            target=target_str,
            explanation=f"Action '{action_type.value}' on '{target_str}'.",
            reason="Unrecognized action defaults to denied.",
        )

    def _build_destructive_decision(
        self,
        action_type: ActionType,
        target: str,
        explanation: str,
        reason: str,
        details: Dict[str, Any],
    ) -> PermissionDecision:
        """Create a destructive decision and register it in ApprovalStore with a bounded TTL."""
        fp = self._compute_fingerprint(action_type, target, details)
        action_id = ""
        expires_at = ""

        if self.require_confirmation_for_destructive:
            try:
                ttl_hours = self.ttl_seconds / 3600.0
                pending = self.approval_store.queue_action(
                    action_type=action_type.value,
                    description=explanation,
                    payload={"target": target, "details": details},
                    permission_key=fp,
                    tier=TIER_HIGH,
                    ttl_hours=ttl_hours,
                )
                action_id = pending.id
                expires_at = pending.expires_at
            except Exception as exc:
                logger.error("Failed to register pending action in ApprovalStore: %s", exc)

        return PermissionDecision(
            allowed=True,
            tier=ActionTier.DESTRUCTIVE,
            needs_confirmation=self.require_confirmation_for_destructive,
            action_type=action_type,
            target=target,
            explanation=explanation,
            reason=reason,
            action_id=action_id,
            fingerprint=fp,
            expires_at=expires_at,
            details=details,
        )

    def authorize(
        self,
        decision: PermissionDecision,
        confirm_callback: Optional[Callable[..., Any]] = None,
        explicit_confirm: bool = False,
        action_id: Optional[str] = None,
        interactive_token: Optional[HumanInteractiveToken] = None,
    ) -> bool:
        """Enforce confirmation if required, bound to action ID and TTL."""
        if not decision.allowed:
            logger.warning("Action %s denied by policy: %s", decision.action_type.value, decision.reason)
            return False

        if not decision.needs_confirmation:
            return True

        act_id = action_id or decision.action_id
        if not act_id:
            # If for any reason no action_id exists, queue one now
            try:
                ttl_hours = self.ttl_seconds / 3600.0
                fp = decision.fingerprint or self._compute_fingerprint(decision.action_type, decision.target, decision.details)
                pending = self.approval_store.queue_action(
                    action_type=decision.action_type.value,
                    description=decision.explanation,
                    payload={"target": decision.target, "details": decision.details},
                    permission_key=fp,
                    tier=TIER_HIGH,
                    ttl_hours=ttl_hours,
                )
                act_id = pending.id
                decision.action_id = act_id
                decision.fingerprint = fp
                decision.expires_at = pending.expires_at
            except Exception as exc:
                logger.error("Failed to queue fallback action in ApprovalStore: %s", exc)
                return False

        act = self.approval_store.get_action(act_id)
        if not act:
            logger.warning("Action %s denied: Action ID %s not found in ApprovalStore.", decision.action_type.value, act_id)
            return False

        # 1. Action type verification
        if act.action_type != decision.action_type.value:
            logger.warning(
                "Action %s denied: Action ID %s action_type mismatch (stored: '%s', requested: '%s').",
                decision.action_type.value,
                act_id,
                act.action_type,
                decision.action_type.value,
            )
            return False

        # 2. Target and payload verification
        act_payload = act.payload if isinstance(act.payload, dict) else {}
        stored_target = act_payload.get("target")
        if stored_target is not None and stored_target != decision.target:
            logger.warning(
                "Action %s denied: Action ID %s target mismatch (stored: '%s', requested: '%s').",
                decision.action_type.value,
                act_id,
                stored_target,
                decision.target,
            )
            return False

        stored_details = act_payload.get("details")
        if stored_details is not None and stored_details != decision.details:
            logger.warning(
                "Action %s denied: Action ID %s payload details mismatch.",
                decision.action_type.value,
                act_id,
            )
            return False

        # 3. Cryptographic Fingerprint Verification
        expected_fp = self._compute_fingerprint(decision.action_type, decision.target, decision.details)
        if act.permission_key != expected_fp or (decision.fingerprint and decision.fingerprint != expected_fp):
            logger.warning(
                "Action %s denied: Action ID %s fingerprint mismatch (stored: '%s', expected: '%s', decision: '%s').",
                decision.action_type.value,
                act_id,
                act.permission_key,
                expected_fp,
                decision.fingerprint,
            )
            return False

        now_iso = datetime.now(timezone.utc).isoformat()
        if act.expires_at and now_iso >= act.expires_at:
            self.approval_store.update_status(act_id, STATUS_EXPIRED)
            logger.warning("Action %s denied: Action %s has expired at %s.", decision.action_type.value, act_id, act.expires_at)
            return False

        if act.status == STATUS_EXECUTED:
            logger.warning(
                "Action %s denied: Action %s was already executed (preventing replay attack).",
                decision.action_type.value,
                act_id,
            )
            return False

        if act.status in (STATUS_DENIED, STATUS_EXPIRED):
            if confirm_callback is not None or explicit_confirm or interactive_token is not None:
                # User/caller is initiating a new authorization attempt: create a fresh pending action
                try:
                    ttl_hours = self.ttl_seconds / 3600.0
                    fp = self._compute_fingerprint(decision.action_type, decision.target, decision.details)
                    act = self.approval_store.queue_action(
                        action_type=decision.action_type.value,
                        description=decision.explanation,
                        payload={"target": decision.target, "details": decision.details},
                        permission_key=fp,
                        tier=TIER_HIGH,
                        ttl_hours=ttl_hours,
                    )
                    act_id = act.id
                    decision.action_id = act_id
                    decision.fingerprint = fp
                    decision.expires_at = act.expires_at
                except Exception as exc:
                    logger.error("Failed to re-queue action: %s", exc)
                    return False
            else:
                logger.warning(
                    "Action %s denied: Action %s is in status '%s'.",
                    decision.action_type.value,
                    act_id,
                    act.status,
                )
                return False

        # Destructive actions (ActionTier.DESTRUCTIVE, including FILE_DELETE, FILE_WRITE overwrite,
        # COMMAND_EXEC destructive, CAMERA_CAPTURE, SCREEN_CAPTURE, TASK_DELETE, etc.) strictly require
        # an authenticated HumanInteractiveToken proving human consent.
        # An unauthenticated boolean flag cannot prove human consent for destructive actions.
        # Neither a bare boolean nor an arbitrary callback can authorize destructive actions.
        # Only an authentic, unexpired, single-use HumanInteractiveToken can authorize destructive actions.
        if explicit_confirm:
            logger.warning(
                "Action %s (%s) denied: destructive action strictly requires an authenticated HumanInteractiveToken; "
                "unauthenticated boolean flag 'explicit_confirm' is rejected.",
                decision.action_type.value,
                act_id,
            )
            self.approval_store.update_status(act_id, STATUS_DENIED)
            return False

        token = interactive_token
        if token is None and confirm_callback is not None:
            prompt_msg = (
                f"[Action #{act_id}] Boss, I need your confirmation: {decision.explanation} "
                f"({decision.reason}) Do you want to proceed?"
            )
            try:
                sig = inspect.signature(confirm_callback)
                if len(sig.parameters) >= 2 or "action_id" in sig.parameters:
                    cb_res = confirm_callback(prompt_msg, action_id=act_id)
                else:
                    cb_res = confirm_callback(prompt_msg)

                if isinstance(cb_res, HumanInteractiveToken):
                    token = cb_res
                elif isinstance(cb_res, bool):
                    logger.warning(
                        "Action %s (%s) denied: bare boolean (%s) returned by confirm_callback. "
                        "Destructive actions strictly require an authenticated HumanInteractiveToken proving human consent.",
                        decision.action_type.value,
                        act_id,
                        cb_res,
                    )
                    self.approval_store.update_status(act_id, STATUS_DENIED)
                    return False
                else:
                    logger.warning(
                        "Action %s (%s) denied: arbitrary callback return (%s) cannot authorize destructive action. "
                        "An authenticated HumanInteractiveToken is strictly required.",
                        decision.action_type.value,
                        act_id,
                        type(cb_res).__name__,
                    )
                    self.approval_store.update_status(act_id, STATUS_DENIED)
                    return False
            except Exception as exc:
                self.approval_store.update_status(act_id, STATUS_DENIED)
                logger.error(
                    "Confirmation callback error for destructive action %s (%s): %s",
                    decision.action_type.value,
                    act_id,
                    exc,
                )
                return False

        if token is None:
            logger.warning(
                "Action %s (%s) denied: destructive action requires an authenticated HumanInteractiveToken; "
                "no token or interactive human confirmation callback was provided.",
                decision.action_type.value,
                act_id,
            )
            self.approval_store.update_status(act_id, STATUS_DENIED)
            return False

        if not self.verify_and_consume_token(
            token=token,
            expected_action_type=decision.action_type,
            expected_target=decision.target,
            expected_action_id=act_id,
        ):
            self.approval_store.update_status(act_id, STATUS_DENIED)
            return False

        self.approval_store.update_status(act_id, STATUS_EXECUTED)
        logger.info(
            "Action %s (%s) authorized via verified HumanInteractiveToken from source '%s'.",
            decision.action_type.value,
            act_id,
            token.source,
        )
        return True


__all__ = [
    "ActionTier",
    "ActionType",
    "CLIConfirmationCapability",
    "HumanInteractiveToken",
    "InteractiveConfirmationCapability",
    "InteractiveConfirmationSource",
    "PermissionDecision",
    "PermissionManager",
    "VoiceConfirmationCapability",
]
