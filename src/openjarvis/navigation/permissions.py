"""Privacy and authorization controls for location data in Tom's navigation subsystem.

Enforces:
- Explicit human authorization for accessing current user location.
- Protection against background tracking or unauthorized location sharing.
- Redaction of precise coordinates from logs and diagnostic traces.
- Strict non-root UID execution guards.
"""

from __future__ import annotations

import logging
from typing import Optional

from openjarvis.automation.permissions import HumanInteractiveToken, PermissionManager
from openjarvis.navigation.models import (
    LocationPermissionDeniedError,
    LocationPermissionRequiredError,
)
from openjarvis.security.root_check import ensure_non_root

logger = logging.getLogger(__name__)


def redact_coordinates(lat: float, lon: float) -> str:
    """Format coordinates for log-safe representation without leaking precise location."""
    # Obfuscate to coarse degree (~11 km) for diagnostics
    return f"approx ({round(lat, 1)}°, {round(lon, 1)}°)"


class LocationAuthorizationGate:
    """Authorization gate governing access to the user's current location."""

    def __init__(
        self,
        permission_manager: Optional[PermissionManager] = None,
        *,
        default_location_permitted: bool = False,
    ) -> None:
        ensure_non_root("LocationAuthorizationGate")
        self._permission_mgr = permission_manager
        self._default_permitted = bool(default_location_permitted)
        self._explicit_grants: set[str] = set()

    def grant_location_access(
        self, session_or_user_id: str = "current_session"
    ) -> None:
        """Explicitly grant location access for the active session."""
        ensure_non_root("LocationAuthorizationGate")
        self._explicit_grants.add(session_or_user_id)
        logger.info("Location access granted for session: %s", session_or_user_id)

    def revoke_location_access(
        self, session_or_user_id: str = "current_session"
    ) -> None:
        """Revoke location access for the active session."""
        ensure_non_root("LocationAuthorizationGate")
        self._explicit_grants.discard(session_or_user_id)
        logger.info("Location access revoked for session: %s", session_or_user_id)

    def is_location_authorized(
        self,
        token: Optional[HumanInteractiveToken] = None,
        session_id: str = "current_session",
        *,
        consume: bool = False,
    ) -> bool:
        """Check whether current location access is authorized.

        When ``consume=True`` (used by ``require_location_authorization``),
        verifies and atomically consumes the single-use token via
        ``PermissionManager.verify_and_consume_token``. When ``consume=False``,
        verifies cryptographic signature, expiry, and non-consumed status
        without consuming the token so pre-checks do not break execution.
        """
        if self._default_permitted or session_id in self._explicit_grants:
            return True

        if token is not None:
            if not isinstance(token, HumanInteractiveToken):
                return False
            if token.action_type not in (
                "location_access",
                "navigation",
                "route_planning",
            ):
                return False
            if self._permission_mgr is None:
                logger.warning(
                    "Location token '%s' rejected: no PermissionManager configured "
                    "for cryptographic verification.",
                    token.token_id,
                )
                return False
            if consume:
                return self._permission_mgr.verify_and_consume_token(
                    token=token,
                    expected_action_type=token.action_type,
                    expected_target=token.target,
                    expected_action_id=token.action_id,
                )
            import hmac as _hmac
            from datetime import datetime, timezone

            if token.token_id in self._permission_mgr._consumed_tokens:
                return False
            expected_sig = self._permission_mgr._sign_token(
                token.token_id,
                token.action_type,
                token.target,
                token.action_id,
                token.expires_at,
                token.source,
            )
            if not _hmac.compare_digest(token.signature, expected_sig):
                return False
            now_iso = datetime.now(timezone.utc).isoformat()
            return now_iso < token.expires_at

        return False

    def require_location_authorization(
        self,
        token: Optional[HumanInteractiveToken] = None,
        session_id: str = "current_session",
    ) -> None:
        """Assert location authorization; raise LocationPermissionRequiredError if denied."""
        ensure_non_root("LocationAuthorizationGate")

        if not self.is_location_authorized(
            token=token, session_id=session_id, consume=True
        ):
            raise LocationPermissionRequiredError(
                "Access to current location requires explicit human permission. "
                "Tom will not invent or access your location without consent."
            )


__all__ = [
    "LocationAuthorizationGate",
    "redact_coordinates",
]
