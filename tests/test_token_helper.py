"""Test-only helper for minting controlled HumanInteractiveTokens for automated testing.

Security:
- This module is located strictly within tests/ and is never imported by production code.
- Mints authentic HumanInteractiveTokens using PermissionManager's internal signing secret,
  allowing test suites to verify downstream execution without disabling or bypassing the
  cryptographic authorization boundary.
"""

from __future__ import annotations

import secrets
from datetime import datetime, timedelta, timezone
from typing import Callable, Optional, Union

from openjarvis.automation.permissions import (
    ActionType,
    HumanInteractiveToken,
    InteractiveConfirmationSource,
    PermissionManager,
)


def create_test_token(
    permission_mgr: PermissionManager,
    action_id: str,
    action_type: Union[ActionType, str],
    target: str,
    source: InteractiveConfirmationSource = InteractiveConfirmationSource.CLI_INTERACTIVE,
    ttl_seconds: int = 60,
) -> HumanInteractiveToken:
    """Issue a cryptographically signed HumanInteractiveToken for test purposes only."""
    act_type_str = action_type.value if hasattr(action_type, "value") else str(action_type)
    tok_id = secrets.token_hex(16)
    now = datetime.now(timezone.utc)
    expires_at = (now + timedelta(seconds=ttl_seconds)).isoformat()
    sig = permission_mgr._sign_token(
        token_id=tok_id,
        action_type=act_type_str,
        target=target,
        action_id=action_id,
        expires_at=expires_at,
        source=source.value,
    )
    token = HumanInteractiveToken(
        token_id=tok_id,
        action_type=act_type_str,
        target=target,
        action_id=action_id,
        expires_at=expires_at,
        source=source.value,
        signature=sig,
    )
    permission_mgr._active_tokens[tok_id] = token
    return token


def create_test_confirmation_callback(
    permission_mgr: PermissionManager,
    action_type: Optional[Union[ActionType, str]] = None,
    target: Optional[str] = None,
    source: InteractiveConfirmationSource = InteractiveConfirmationSource.CLI_INTERACTIVE,
) -> Callable[..., HumanInteractiveToken]:
    """Create a callback that dynamically generates a valid HumanInteractiveToken for the pending action_id."""
    def _cb(prompt: str, action_id: Optional[str] = None) -> HumanInteractiveToken:
        act_id = action_id or ""
        act = permission_mgr.approval_store.get_action(act_id)
        if act:
            act_payload = act.payload if isinstance(act.payload, dict) else {}
            act_target = target or str(act_payload.get("target", "test"))
            act_type = action_type or act.action_type
        else:
            act_target = target or "test"
            act_type = action_type or "file_delete"
        return create_test_token(
            permission_mgr,
            action_id=act_id,
            action_type=act_type,
            target=act_target,
            source=source,
        )
    return _cb
