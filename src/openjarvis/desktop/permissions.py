"""Desktop Interaction Authorization & Permission Gate for Tom / OpenJarvis (Substage 10.3).

Enforces strict, centralized authorization for desktop operations:
- Launching desktop applications (especially sensitive apps like terminals and settings).
- User-interface window interactions and closures.
- Keyboard and mouse input event gating.
- Reuses existing HumanInteractiveToken and PermissionManager architecture.
- Rejects all caller-supplied boolean flags (e.g. confirm=True) with BooleanConfirmationRejectedError.
- Enforces cryptographic token validity, expiration, single-use consumption, replay prevention,
  exact target matching, and parameter fingerprint integrity.
- Sanitizes all audit logging with CredentialStripper.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import hmac
import json
import logging
from pathlib import Path
import threading
from typing import Any, Dict, List, Optional, Set, Tuple, Union

from openjarvis.automation.permissions import (
    HumanInteractiveToken,
    InteractiveConfirmationSource,
    PermissionManager,
)
from openjarvis.desktop.models import (
    BooleanConfirmationRejectedError,
    DesktopActionRequest,
    DesktopActionType,
    DesktopAuthorizationError,
    DesktopAuthorizationResult,
    DesktopParameterTamperingError,
    DesktopTokenExpiredError,
    DesktopTokenMismatchError,
    DesktopTokenReplayError,
    DesktopTokenRequiredError,
    SensitiveAppRequiresAuthError,
    WaylandUnsupportedOperationError,
)
from openjarvis.security.credential_stripper import CredentialStripper
from openjarvis.security.root_check import ensure_non_root
from openjarvis.tools.approval_store import (
    ApprovalStore,
    STATUS_DENIED,
    STATUS_EXECUTED,
    STATUS_EXPIRED,
    STATUS_PENDING,
    TIER_HIGH,
)

logger = logging.getLogger(__name__)

# Standard sensitive desktop applications requiring explicit interactive tokens
DEFAULT_SENSITIVE_DESKTOP_APPS: Set[str] = {
    "gnome-terminal",
    "xterm",
    "ptyxis",
    "alacritty",
    "kitty",
    "tilix",
    "gnome-control-center",
    "gparted",
    "dconf-editor",
    "seahorse",
    "system-config-users",
}


class DesktopAuthorizationGate:
    """Centralized authorization gate governing desktop automation actions."""

    def __init__(
        self,
        permission_manager: Optional[PermissionManager] = None,
        approval_store: Optional[ApprovalStore] = None,
        ttl_seconds: int = 120,
        sensitive_apps: Optional[Set[str]] = None,
    ) -> None:
        """Initialize the desktop authorization gate.

        Args:
            permission_manager: Existing PermissionManager instance to reuse.
            approval_store: Existing ApprovalStore instance to reuse.
            ttl_seconds: Bounded lifetime for issued authorization requests.
            sensitive_apps: Set of application identifiers requiring interactive tokens.
        """
        ensure_non_root("DesktopAuthorizationGate")
        self._lock = threading.Lock()
        self._ttl_seconds = max(1, int(ttl_seconds))
        self._permission_manager = permission_manager or PermissionManager(
            approval_store=approval_store,
            ttl_seconds=self._ttl_seconds,
        )
        self._approval_store = approval_store or self._permission_manager.approval_store
        self._sensitive_apps = (
            set(sensitive_apps)
            if sensitive_apps is not None
            else set(DEFAULT_SENSITIVE_DESKTOP_APPS)
        )
        self._consumed_token_ids: Set[str] = set()
        self._stripper = CredentialStripper()

        # Action types that strictly require human authorization under all circumstances
        self._strictly_gated_actions: Set[DesktopActionType] = {
            DesktopActionType.KEYBOARD_INPUT,
            DesktopActionType.MOUSE_INPUT,
            DesktopActionType.WINDOW_CLOSE,
            DesktopActionType.SYSTEM_SETTING,
        }

    @property
    def permission_manager(self) -> PermissionManager:
        """Access the underlying PermissionManager."""
        return self._permission_manager

    @property
    def approval_store(self) -> ApprovalStore:
        """Access the underlying ApprovalStore."""
        return self._approval_store

    @property
    def _consumed_tokens(self) -> Set[str]:
        """Access the set of consumed token IDs for inspection and testing."""
        return self._consumed_token_ids

    @staticmethod
    def compute_parameter_fingerprint(
        action_type: Union[DesktopActionType, str],
        target: str,
        parameters: Optional[Dict[str, Any]] = None,
    ) -> str:
        """Compute a canonical SHA-256 fingerprint binding action type, target, and parameters.

        Args:
            action_type: Desktop action type.
            target: Normalized target (window, executable, or element identifier).
            parameters: Action parameters (coordinates, keystrokes, arguments, etc.).

        Returns:
            Formatted fingerprint string: "{action_type}:{sha256_prefix}".
        """
        act_type_str = (
            action_type.value
            if isinstance(action_type, DesktopActionType)
            else str(action_type)
        )
        target_clean = str(target).strip()
        params = parameters if parameters is not None else {}
        canonical_payload = json.dumps(
            params, sort_keys=True, separators=(",", ":"), ensure_ascii=True
        )
        raw = f"{act_type_str}:{target_clean}:{canonical_payload}".encode("utf-8")
        digest = hashlib.sha256(raw).hexdigest()
        return f"{act_type_str}:{digest[:32]}"

    def is_authorization_required(self, request: DesktopActionRequest) -> bool:
        """Determine whether the specified desktop action request requires human authorization.

        Args:
            request: Action request to evaluate.

        Returns:
            True if an authenticated HumanInteractiveToken is strictly required; False otherwise.
        """
        # 1. Destructive or explicitly marked sensitive actions always require authorization
        if request.is_destructive or request.is_sensitive:
            return True

        # 2. Inherently gated action types (input injection, window closure, system settings)
        if request.action_type in self._strictly_gated_actions:
            return True

        # 3. Application launches for sensitive tools (terminals, control center, etc.)
        if request.action_type == DesktopActionType.APP_LAUNCH:
            target_norm = request.target.strip().lower()
            target_name = Path(target_norm).name.lower()
            if (
                target_norm in self._sensitive_apps
                or target_name in self._sensitive_apps
            ):
                return True

        return False

    def _check_boolean_rejection(
        self, request: DesktopActionRequest, **kwargs: Any
    ) -> None:
        """Verify that caller has not supplied a boolean flag to bypass or substitute for a token.

        Raises:
            BooleanConfirmationRejectedError: If any boolean confirmation argument is detected.
        """
        # Check request.auth_token
        if isinstance(request.auth_token, bool):
            raise BooleanConfirmationRejectedError(
                "Caller-supplied boolean auth_token=True/False is strictly forbidden. "
                "An authentic HumanInteractiveToken is required."
            )

        # Check kwargs
        forbidden_keys = (
            "confirm",
            "explicit_confirm",
            "force",
            "confirmed",
            "bypass",
            "auth_token",
        )
        for key in forbidden_keys:
            if key in kwargs and isinstance(kwargs[key], bool):
                raise BooleanConfirmationRejectedError(
                    f"Caller-supplied boolean '{key}={kwargs[key]}' is strictly forbidden. "
                    "An authentic HumanInteractiveToken is required."
                )

    @staticmethod
    def _redact_parameters_for_store(
        parameters: Optional[Dict[str, Any]],
    ) -> Dict[str, Any]:
        """Redact sensitive plaintext text fields before persisting to ApprovalStore."""
        params = dict(parameters) if parameters is not None else {}
        if "text" in params and params["text"] is not None:
            text_val = str(params["text"])
            params["text"] = {"_redacted": True, "char_count": len(text_val)}
        return params

    def register_action(
        self,
        request: DesktopActionRequest,
        ttl_seconds: Optional[int] = None,
    ) -> str:
        """Register a pending desktop action in ApprovalStore and bind its parameter fingerprint.

        Args:
            request: Action request to register.
            ttl_seconds: Optional custom TTL in seconds.

        Returns:
            Unique action ID in ApprovalStore.
        """
        with self._lock:
            act_type_str = (
                request.action_type.value
                if isinstance(request.action_type, DesktopActionType)
                else str(request.action_type)
            )
            target_clean = request.target.strip()
            fp = self.compute_parameter_fingerprint(
                request.action_type, target_clean, request.parameters
            )
            effective_ttl = max(1, int(ttl_seconds or self._ttl_seconds))
            ttl_hours = effective_ttl / 3600.0

            description = (
                request.description
                or f"Desktop action '{act_type_str}' on target '{target_clean}'"
            )
            safe_desc = self._stripper.strip(description)
            payload = {
                "target": target_clean,
                "parameters": self._redact_parameters_for_store(request.parameters),
                "fingerprint": fp,
                "is_sensitive": request.is_sensitive,
                "is_destructive": request.is_destructive,
            }

            pending = self._approval_store.queue_action(
                action_type=act_type_str,
                description=safe_desc,
                payload=payload,
                permission_key=fp,
                tier=TIER_HIGH,
                ttl_hours=ttl_hours,
            )

            request.action_id = pending.id
            logger.info(
                "Registered pending desktop action %s: %s (fp=%s)",
                pending.id,
                safe_desc,
                fp,
            )
            return pending.id

    def authorize(
        self,
        request: DesktopActionRequest,
        **kwargs: Any,
    ) -> DesktopAuthorizationResult:
        """Evaluate, authenticate, and authorize a desktop action request.

        Args:
            request: DesktopActionRequest containing action metadata, target, parameters, and auth_token.
            **kwargs: Extra parameters (checked for forbidden boolean flags).

        Returns:
            DesktopAuthorizationResult with authorized=True and audit details.

        Raises:
            BooleanConfirmationRejectedError: If any boolean confirmation argument is detected.
            DesktopTokenRequiredError: If an interactive token is required but missing.
            DesktopTokenExpiredError: If the supplied token or pending action has expired.
            DesktopTokenReplayError: If the token or pending action was already consumed/executed.
            DesktopTokenMismatchError: If the token target, action_type, or action_id does not match.
            DesktopParameterTamperingError: If action parameters differ from the authorized request.
            DesktopAuthorizationError: If cryptographic signature or provenance verification fails.
        """
        # 1. Enforce strict rejection of boolean confirmation flags
        self._check_boolean_rejection(request, **kwargs)

        now_iso = datetime.now(timezone.utc).isoformat()
        req_fp = self.compute_parameter_fingerprint(
            request.action_type, request.target, request.parameters
        )

        # 2. Check if authorization is required
        requires_auth = self.is_authorization_required(request)
        if not requires_auth:
            logger.debug(
                "Desktop action '%s' on '%s' does not require interactive authorization.",
                request.action_type.value,
                request.target,
            )
            return DesktopAuthorizationResult(
                authorized=True,
                action_type=request.action_type,
                target=request.target,
                action_id=request.action_id or "",
                parameter_fingerprint=req_fp,
                token_id=None,
                source=None,
                reason="Non-sensitive action permitted automatically.",
                error_message=None,
                timestamp=now_iso,
            )

        # 3. Thread-safe token evaluation and atomic consumption
        with self._lock:
            # Token presence check
            if request.auth_token is None:
                msg = f"Action '{request.action_type.value}' on target '{request.target}' strictly requires an authenticated HumanInteractiveToken."
                logger.warning(msg)
                raise DesktopTokenRequiredError(msg)

            # Token type check
            if not isinstance(request.auth_token, HumanInteractiveToken):
                msg = f"Invalid authorization token type: expected HumanInteractiveToken, got '{type(request.auth_token).__name__}'."
                logger.warning(msg)
                raise DesktopAuthorizationError(msg)

            token: HumanInteractiveToken = request.auth_token

            # Replay check (Gate cache and PermissionManager consumed set)
            if (
                token.token_id in self._consumed_token_ids
                or token.token_id in self._permission_manager._consumed_tokens
            ):
                msg = f"Replay attack detected: token '{token.token_id}' has already been consumed."
                logger.warning(msg)
                raise DesktopTokenReplayError(msg)

            # Token expiration check
            if now_iso >= token.expires_at:
                msg = f"Token '{token.token_id}' expired at {token.expires_at} (current time: {now_iso})."
                logger.warning(msg)
                raise DesktopTokenExpiredError(msg)

            # Action type binding check
            req_act_type = (
                request.action_type.value
                if isinstance(request.action_type, DesktopActionType)
                else str(request.action_type)
            )
            if token.action_type != req_act_type:
                msg = f"Token action_type mismatch: expected '{req_act_type}', got '{token.action_type}'."
                logger.warning(msg)
                raise DesktopTokenMismatchError(msg)

            # Target binding check (supports exact match or normalized binary name match for apps)
            token_target = token.target.strip().lower()
            req_target = request.target.strip().lower()
            target_matched = token_target == req_target
            if (
                not target_matched
                and request.action_type == DesktopActionType.APP_LAUNCH
            ):
                token_basename = Path(token_target).name.lower()
                req_basename = Path(req_target).name.lower()
                target_matched = (
                    (token_target == req_basename)
                    or (token_basename == req_target)
                    or (token_basename == req_basename)
                )

            if not target_matched:
                msg = f"Token target mismatch: expected '{request.target}', got '{token.target}'."
                logger.warning(msg)
                raise DesktopTokenMismatchError(msg)

            # Action ID binding and ApprovalStore parameter integrity verification
            act_id = token.action_id
            if request.action_id and request.action_id != act_id:
                msg = f"Token action_id mismatch: expected '{request.action_id}', got '{act_id}'."
                logger.warning(msg)
                raise DesktopTokenMismatchError(msg)

            # Inspect ApprovalStore record if registered (fail closed if missing)
            if act_id:
                act = self._approval_store.get_action(act_id)
                if not act:
                    msg = f"Action ID '{act_id}' not found in ApprovalStore; failing closed."
                    logger.warning(msg)
                    raise DesktopAuthorizationError(msg)
                if act:
                    if act.status == STATUS_EXECUTED:
                        msg = f"Action ID '{act_id}' in ApprovalStore was already executed (replay attack)."
                        logger.warning(msg)
                        raise DesktopTokenReplayError(msg)
                    if act.status in (STATUS_DENIED, STATUS_EXPIRED):
                        msg = f"Action ID '{act_id}' in ApprovalStore is in terminal status '{act.status}'."
                        logger.warning(msg)
                        raise DesktopTokenExpiredError(msg)

                    # Parameter fingerprint check
                    if act.permission_key and act.permission_key != req_fp:
                        msg = (
                            f"Parameter tampering detected: requested action fingerprint '{req_fp}' "
                            f"does not match authorized fingerprint '{act.permission_key}'."
                        )
                        logger.warning(msg)
                        raise DesktopParameterTamperingError(msg)

                    # Payload parameter equality check (redacted text fields compared safely)
                    if isinstance(act.payload, dict):
                        stored_params = act.payload.get("parameters")
                        expected_params = self._redact_parameters_for_store(
                            request.parameters
                        )
                        if (
                            stored_params is not None
                            and stored_params != expected_params
                        ):
                            msg = "Parameter tampering detected: request parameters differ from registered action payload."
                            logger.warning(msg)
                            raise DesktopParameterTamperingError(msg)

            # Cryptographic signature verification
            expected_sig = self._permission_manager._sign_token(
                token_id=token.token_id,
                action_type=token.action_type,
                target=token.target,
                action_id=token.action_id,
                expires_at=token.expires_at,
                source=token.source,
            )
            if not hmac.compare_digest(token.signature, expected_sig):
                msg = f"Token '{token.token_id}' failed cryptographic HMAC-SHA256 signature verification."
                logger.warning(msg)
                raise DesktopAuthorizationError(msg)

            # Consume the token for single-use replay prevention
            self._consumed_token_ids.add(token.token_id)
            self._permission_manager._consumed_tokens.add(token.token_id)
            self._permission_manager._active_tokens.pop(token.token_id, None)

            if act_id:
                self._approval_store.update_status(act_id, STATUS_EXECUTED)

            safe_target = self._stripper.strip(request.target)
            logger.info(
                "Authorized desktop action '%s' on '%s' via single-use token %s from source '%s'.",
                req_act_type,
                safe_target,
                token.token_id,
                token.source,
            )

            return DesktopAuthorizationResult(
                authorized=True,
                action_type=request.action_type,
                target=request.target,
                action_id=act_id,
                parameter_fingerprint=req_fp,
                token_id=token.token_id,
                source=token.source,
                reason="Authorized via verified single-use HumanInteractiveToken.",
                error_message=None,
                timestamp=now_iso,
            )

    # -------------------------------------------------------------------------
    # Prepared Action Boundaries (Substage 10.3: Gating Only)
    # -------------------------------------------------------------------------

    def prepare_keyboard_input(
        self, request: DesktopActionRequest, **kwargs: Any
    ) -> DesktopActionRequest:
        """Validate and authorize a keyboard input request without injecting events.

        Args:
            request: DesktopActionRequest specifying keyboard text or key combinations.
            **kwargs: Extra parameters.

        Returns:
            Validated and authorized DesktopActionRequest.

        Raises:
            DesktopAuthorizationError: If authorization fails.
            ValueError: If action_type is not KEYBOARD_INPUT.
        """
        if request.action_type != DesktopActionType.KEYBOARD_INPUT:
            raise ValueError(
                f"Expected action_type KEYBOARD_INPUT, got {request.action_type}."
            )

        self.authorize(request, **kwargs)
        return request

    def prepare_mouse_input(
        self, request: DesktopActionRequest, **kwargs: Any
    ) -> DesktopActionRequest:
        """Validate and authorize a mouse input request without injecting events.

        Args:
            request: DesktopActionRequest specifying mouse coordinates and button actions.
            **kwargs: Extra parameters.

        Returns:
            Validated and authorized DesktopActionRequest.

        Raises:
            DesktopAuthorizationError: If authorization fails.
            ValueError: If action_type is not MOUSE_INPUT.
        """
        if request.action_type != DesktopActionType.MOUSE_INPUT:
            raise ValueError(
                f"Expected action_type MOUSE_INPUT, got {request.action_type}."
            )

        self.authorize(request, **kwargs)
        return request

    def prepare_window_action(
        self, request: DesktopActionRequest, **kwargs: Any
    ) -> DesktopActionRequest:
        """Validate and authorize a window interaction or closure request.

        Args:
            request: DesktopActionRequest specifying window target and interaction.
            **kwargs: Extra parameters.

        Returns:
            Validated and authorized DesktopActionRequest.

        Raises:
            DesktopAuthorizationError: If authorization fails.
            WaylandUnsupportedOperationError: If window move/resize/repositioning is attempted.
            ValueError: If action_type is neither WINDOW_INTERACT nor WINDOW_CLOSE.
        """
        if request.action_type not in (
            DesktopActionType.WINDOW_INTERACT,
            DesktopActionType.WINDOW_CLOSE,
        ):
            raise ValueError(
                f"Expected WINDOW_INTERACT or WINDOW_CLOSE, got {request.action_type}."
            )

        # Enforce Wayland boundary restrictions
        operation = str(request.parameters.get("operation", "")).lower()
        if operation in ("move", "resize", "minimize", "maximize"):
            raise WaylandUnsupportedOperationError(
                f"Window operation '{operation}' is prohibited by GNOME Wayland compositor restrictions."
            )

        self.authorize(request, **kwargs)
        return request


__all__ = [
    "DEFAULT_SENSITIVE_DESKTOP_APPS",
    "DesktopAuthorizationGate",
]
