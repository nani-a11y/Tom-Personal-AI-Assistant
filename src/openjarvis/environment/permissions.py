"""Centralized authorization gate for smart environment device control (Stage 11.2).

Enforces strict, centralized authorization for state-changing smart device actions:
- Turning smart lights on and off.
- Setting brightness levels.
- Reuses existing HumanInteractiveToken and PermissionManager architecture.
- Rejects all caller-supplied boolean flags (e.g. confirm=True) with BooleanConfirmationRejectedError.
- Enforces cryptographic token validity, expiration, single-use consumption, replay prevention,
  exact target/device_id matching, and parameter fingerprint integrity.
- Sanitizes all audit logging with CredentialStripper.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import logging
import threading
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Set, Union

from openjarvis.automation.permissions import (
    HumanInteractiveToken,
    InteractiveConfirmationSource,
    PermissionManager,
)
from openjarvis.environment.models import (
    BooleanConfirmationRejectedError,
    DeviceActionRequest,
    DeviceActionType,
    EnvironmentAuthorizationError,
    EnvironmentParameterTamperingError,
    EnvironmentTokenExpiredError,
    EnvironmentTokenMismatchError,
    EnvironmentTokenReplayError,
    EnvironmentTokenRequiredError,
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


class EnvironmentAuthorizationGate:
    """Centralized authorization gate governing state-changing smart environment actions."""

    def __init__(
        self,
        permission_manager: Optional[PermissionManager] = None,
        approval_store: Optional[ApprovalStore] = None,
        ttl_seconds: int = 120,
    ) -> None:
        ensure_non_root("EnvironmentAuthorizationGate")
        self._lock = threading.Lock()
        self._ttl_seconds = max(1, int(ttl_seconds))
        self._permission_manager = permission_manager or PermissionManager(
            approval_store=approval_store,
            ttl_seconds=self._ttl_seconds,
        )
        self._approval_store = approval_store or self._permission_manager.approval_store
        self._consumed_token_ids: Set[str] = set()
        self._stripper = CredentialStripper()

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
        action_type: Union[DeviceActionType, str],
        device_id: str,
        parameters: Optional[Dict[str, Any]] = None,
    ) -> str:
        """Compute a canonical SHA-256 fingerprint binding action type, device ID, and parameters.

        Args:
            action_type: Device action type (turn_on, turn_off, set_brightness).
            device_id: Target device identifier.
            parameters: Action parameters (e.g. brightness value).

        Returns:
            Formatted fingerprint string: "{action_type}:{sha256_prefix}".
        """
        act_type_str = (
            action_type.value
            if isinstance(action_type, DeviceActionType)
            else str(action_type)
        )
        dev_clean = str(device_id).strip()
        params = parameters if parameters is not None else {}
        canonical_payload = json.dumps(
            params, sort_keys=True, separators=(",", ":"), ensure_ascii=True
        )
        raw = f"{act_type_str}:{dev_clean}:{canonical_payload}".encode("utf-8")
        digest = hashlib.sha256(raw).hexdigest()
        return f"{act_type_str}:{digest[:32]}"

    def _check_boolean_rejection(
        self, request: DeviceActionRequest, **kwargs: Any
    ) -> None:
        """Verify that caller has not supplied a boolean flag to bypass or substitute for a token.

        Raises:
            BooleanConfirmationRejectedError: If any boolean confirmation argument is detected.
        """
        if isinstance(request.auth_token, bool):
            raise BooleanConfirmationRejectedError(
                "Caller-supplied boolean auth_token=True/False is strictly forbidden. "
                "An authentic HumanInteractiveToken is required."
            )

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

    def register_action(
        self,
        request: DeviceActionRequest,
        ttl_seconds: Optional[int] = None,
    ) -> str:
        """Register a pending device control action in ApprovalStore and bind its parameter fingerprint.

        Args:
            request: Action request to register.
            ttl_seconds: Optional custom TTL in seconds.

        Returns:
            Unique action ID in ApprovalStore.
        """
        ensure_non_root("EnvironmentAuthorizationGate")
        with self._lock:
            act_type_str = (
                request.action_type.value
                if isinstance(request.action_type, DeviceActionType)
                else str(request.action_type)
            )
            dev_clean = request.device_id.strip()
            fp = self.compute_parameter_fingerprint(
                request.action_type, dev_clean, request.parameters
            )
            effective_ttl = max(1, int(ttl_seconds or self._ttl_seconds))
            ttl_hours = effective_ttl / 3600.0

            description = (
                request.description
                or f"Device control action '{act_type_str}' on '{dev_clean}'"
            )
            safe_desc = self._stripper.strip(description)
            safe_params = {
                k: (self._stripper.strip(v) if isinstance(v, str) else v)
                for k, v in request.parameters.items()
            }
            payload = {
                "target": dev_clean,
                "parameters": safe_params,
                "fingerprint": fp,
                "device_id": dev_clean,
                "action_type": act_type_str,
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
                "Registered pending device control action %s: %s (fp=%s)",
                pending.id,
                safe_desc,
                fp,
            )
            return pending.id

    def authorize(
        self,
        request: DeviceActionRequest,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        """Authenticate, validate, and authorize a device action request.

        Enforces single-use atomic token consumption, signature verification,
        device ID and action binding, and parameter fingerprint integrity.

        Raises:
            BooleanConfirmationRejectedError: If boolean bypass detected.
            EnvironmentTokenRequiredError: If auth_token is None.
            EnvironmentAuthorizationError: If token signature or structure invalid.
            EnvironmentTokenExpiredError: If token or pending action expired.
            EnvironmentTokenReplayError: If token was already consumed.
            EnvironmentTokenMismatchError: If device_id or action_type does not match token.
            EnvironmentParameterTamperingError: If parameters differ from authorized fingerprint.
        """
        ensure_non_root("EnvironmentAuthorizationGate")

        # 1. Enforce strict rejection of boolean confirmation flags
        self._check_boolean_rejection(request, **kwargs)

        now_iso = datetime.now(timezone.utc).isoformat()
        req_fp = self.compute_parameter_fingerprint(
            request.action_type, request.device_id, request.parameters
        )

        with self._lock:
            # 2. Token presence check
            if request.auth_token is None:
                msg = f"Action '{request.action_type}' on device '{request.device_id}' strictly requires an authenticated HumanInteractiveToken."
                logger.warning(msg)
                raise EnvironmentTokenRequiredError(msg)

            # 3. Token type check
            if not isinstance(request.auth_token, HumanInteractiveToken):
                msg = f"Invalid authorization token type: expected HumanInteractiveToken, got '{type(request.auth_token).__name__}'."
                logger.warning(msg)
                raise EnvironmentAuthorizationError(msg)

            token: HumanInteractiveToken = request.auth_token

            # 4. Replay check (Gate consumed set + PermissionManager consumed set)
            if (
                token.token_id in self._consumed_token_ids
                or token.token_id in self._permission_manager._consumed_tokens
            ):
                msg = f"Replay attack detected: token '{token.token_id}' has already been consumed."
                logger.warning(msg)
                raise EnvironmentTokenReplayError(msg)

            # 5. Expiration check
            if now_iso >= token.expires_at:
                msg = f"Token '{token.token_id}' expired at {token.expires_at} (current time: {now_iso})."
                logger.warning(msg)
                raise EnvironmentTokenExpiredError(msg)

            # 6. Action type binding check
            req_act_type = (
                request.action_type.value
                if isinstance(request.action_type, DeviceActionType)
                else str(request.action_type)
            )
            # Token action_type may be generic "device_control" or exact req_act_type
            allowed_act_types = {req_act_type, "device_control", "smart_device_control"}
            if token.action_type not in allowed_act_types:
                msg = f"Token action_type mismatch: expected one of {allowed_act_types}, got '{token.action_type}'."
                logger.warning(msg)
                raise EnvironmentTokenMismatchError(msg)

            # 7. Device ID / target binding check
            token_target = token.target.strip().lower()
            req_target = request.device_id.strip().lower()
            if token_target != req_target:
                msg = f"Token target mismatch: expected device '{request.device_id}', got '{token.target}'."
                logger.warning(msg)
                raise EnvironmentTokenMismatchError(msg)

            # 8. Action ID binding and parameter fingerprint verification
            act_id = token.action_id
            if request.action_id and request.action_id != act_id:
                msg = f"Token action_id mismatch: expected '{request.action_id}', got '{act_id}'."
                logger.warning(msg)
                raise EnvironmentTokenMismatchError(msg)

            if act_id:
                act = self._approval_store.get_action(act_id)
                if not act:
                    msg = f"Action ID '{act_id}' not found in ApprovalStore; failing closed."
                    logger.warning(msg)
                    raise EnvironmentAuthorizationError(msg)
                if act:
                    if act.status == STATUS_EXECUTED:
                        msg = f"Action ID '{act_id}' in ApprovalStore was already executed (replay attack)."
                        logger.warning(msg)
                        raise EnvironmentTokenReplayError(msg)
                    if act.status in (STATUS_DENIED, STATUS_EXPIRED):
                        msg = f"Action ID '{act_id}' in ApprovalStore is in terminal status '{act.status}'."
                        logger.warning(msg)
                        raise EnvironmentTokenExpiredError(msg)

                    payload = act.payload if isinstance(act.payload, dict) else {}
                    stored_fp = payload.get("fingerprint")
                    if stored_fp and stored_fp != req_fp:
                        msg = (
                            f"Parameter tampering detected: requested action fingerprint '{req_fp}' "
                            f"does not match authorized fingerprint '{stored_fp}'."
                        )
                        logger.warning(msg)
                        raise EnvironmentParameterTamperingError(msg)

            # 9. Cryptographic HMAC signature check
            expected_sig = self._permission_manager._sign_token(
                token.token_id,
                token.action_type,
                token.target,
                token.action_id,
                token.expires_at,
                token.source,
            )
            if not hmac.compare_digest(token.signature, expected_sig):
                msg = f"Token '{token.token_id}' failed cryptographic signature verification."
                logger.warning(msg)
                raise EnvironmentAuthorizationError(msg)

            # 10. Single-use atomic consumption
            self._consumed_token_ids.add(token.token_id)
            self._permission_manager._consumed_tokens.add(token.token_id)
            self._permission_manager._active_tokens.pop(token.token_id, None)

            if act_id:
                self._approval_store.update_status(act_id, STATUS_EXECUTED)

            logger.info(
                "Authorized device action '%s' on '%s' (token=%s, fp=%s)",
                req_act_type,
                request.device_id,
                token.token_id[:8],
                req_fp,
            )

            return {
                "authorized": True,
                "action_type": req_act_type,
                "device_id": request.device_id,
                "action_id": act_id,
                "fingerprint": req_fp,
                "token_id": token.token_id,
                "timestamp": now_iso,
            }


__all__ = ["EnvironmentAuthorizationGate"]
