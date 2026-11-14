"""Comprehensive test suite for Tom Desktop Authorization & Permission Gate (Substage 10.3).

Verifies:
1. Reusing existing HumanInteractiveToken and PermissionManager without competing token systems.
2. Valid token grants authorization for sensitive applications and gated desktop actions.
3. Strict single-use consumption and replay attack prevention.
4. Expiration enforcement (past expires_at).
5. Exact target matching (and application normalized matching).
6. Action type binding (mismatches fail closed).
7. Action ID binding and canonical parameter integrity / tampering detection.
8. Complete rejection of caller-supplied booleans (confirm=True, force=True, auth_token=True).
9. Gated actions (keyboard, mouse, window close, system settings) strictly require interactive tokens.
10. Wayland boundary enforcement on window move/resize operations.
11. Clean integration with SafeAppLauncher.
12. Thread-safe atomic token consumption preventing concurrent race exploitation.
13. Source provenance tracking (CLI vs Voice).
14. Credential stripping in logs.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import MagicMock, patch

from openjarvis.automation.permissions import (
    HumanInteractiveToken,
    InteractiveConfirmationSource,
    PermissionManager,
)
from openjarvis.desktop.app_launcher import (
    DEFAULT_ALLOWED_APPS,
    AppLaunchPolicy,
    AppLaunchRequest,
    ProcessTracker,
    SafeAppLauncher,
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
from openjarvis.desktop.permissions import (
    DEFAULT_SENSITIVE_DESKTOP_APPS,
    DesktopAuthorizationGate,
)
from openjarvis.tools.approval_store import (
    ApprovalStore,
    STATUS_EXECUTED,
    STATUS_PENDING,
)
from tests.test_token_helper import create_test_token


class TestDesktopAuthorizationGate(unittest.TestCase):
    """Test suite for DesktopAuthorizationGate in Substage 10.3."""

    def setUp(self) -> None:
        self.temp_dir = tempfile.mkdtemp(prefix="tom_desktop_auth_test_")
        self.db_path = Path(self.temp_dir) / "test_approvals.db"
        self.approval_store = ApprovalStore(db_path=self.db_path)
        self.perm_mgr = PermissionManager(approval_store=self.approval_store, ttl_seconds=120)
        self.gate = DesktopAuthorizationGate(
            permission_manager=self.perm_mgr,
            approval_store=self.approval_store,
            ttl_seconds=120,
        )

        # Temporary executable for testing launcher integration
        self.bin_dir = Path(self.temp_dir) / "bin"
        self.bin_dir.mkdir(parents=True, exist_ok=True)
        self.fake_terminal = self.bin_dir / "gnome-terminal"
        self.fake_terminal.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
        self.fake_terminal.chmod(0o755)

        self.fake_calc = self.bin_dir / "gnome-calculator"
        self.fake_calc.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
        self.fake_calc.chmod(0o755)

        policy = AppLaunchPolicy(
            allowed_executables={
                str(self.fake_terminal),
                "gnome-terminal",
                str(self.fake_calc),
                "gnome-calculator",
            },
            sensitive_executables={
                str(self.fake_terminal),
                "gnome-terminal",
            },
            execution_deferred=True,
        )
        self.launcher = SafeAppLauncher(
            policy=policy,
            process_tracker=ProcessTracker(),
            auth_gate=self.gate,
        )

    def tearDown(self) -> None:
        self.approval_store.close()
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    # =========================================================================
    # 1. Valid Token Authorization & Consumption
    # =========================================================================

    def test_valid_token_authorizes_sensitive_action(self) -> None:
        """Verify an authentic HumanInteractiveToken authorizes a sensitive action."""
        req = DesktopActionRequest(
            action_type=DesktopActionType.APP_LAUNCH,
            target="gnome-terminal",
            parameters={"args": ["--help"]},
            is_sensitive=True,
        )
        act_id = self.gate.register_action(req)
        req.action_id = act_id

        token = create_test_token(
            permission_mgr=self.perm_mgr,
            action_id=act_id,
            action_type=DesktopActionType.APP_LAUNCH.value,
            target="gnome-terminal",
            source=InteractiveConfirmationSource.CLI_INTERACTIVE,
            ttl_seconds=60,
        )
        req.auth_token = token

        result = self.gate.authorize(req)
        self.assertTrue(result.authorized)
        self.assertEqual(result.token_id, token.token_id)
        self.assertEqual(result.action_id, act_id)
        self.assertEqual(result.source, InteractiveConfirmationSource.CLI_INTERACTIVE.value)

        # Token must be consumed
        self.assertIn(token.token_id, self.gate._consumed_token_ids)
        self.assertIn(token.token_id, self.perm_mgr._consumed_tokens)
        self.assertNotIn(token.token_id, self.perm_mgr._active_tokens)

        # Approval store record must be marked EXECUTED
        stored_act = self.approval_store.get_action(act_id)
        self.assertIsNotNone(stored_act)
        self.assertEqual(stored_act.status, STATUS_EXECUTED)

    def test_voice_interactive_token_provenance(self) -> None:
        """Verify tokens issued via voice confirmation preserve voice provenance."""
        req = DesktopActionRequest(
            action_type=DesktopActionType.KEYBOARD_INPUT,
            target="gedit",
            parameters={"text": "Voice-approved typing"},
            is_sensitive=True,
        )
        act_id = self.gate.register_action(req)
        req.action_id = act_id

        voice_token = create_test_token(
            permission_mgr=self.perm_mgr,
            action_id=act_id,
            action_type=DesktopActionType.KEYBOARD_INPUT.value,
            target="gedit",
            source=InteractiveConfirmationSource.VOICE_INTERACTIVE,
            ttl_seconds=60,
        )
        req.auth_token = voice_token

        result = self.gate.authorize(req)
        self.assertTrue(result.authorized)
        self.assertEqual(result.source, InteractiveConfirmationSource.VOICE_INTERACTIVE.value)

    # =========================================================================
    # 2. Replay Prevention
    # =========================================================================

    def test_replay_attack_with_consumed_token_rejected(self) -> None:
        """Verify calling authorize a second time with the same token raises DesktopTokenReplayError."""
        req = DesktopActionRequest(
            action_type=DesktopActionType.APP_LAUNCH,
            target="gnome-terminal",
            is_sensitive=True,
        )
        act_id = self.gate.register_action(req)
        req.action_id = act_id

        token = create_test_token(
            permission_mgr=self.perm_mgr,
            action_id=act_id,
            action_type=DesktopActionType.APP_LAUNCH.value,
            target="gnome-terminal",
        )
        req.auth_token = token

        # First authorization succeeds
        res1 = self.gate.authorize(req)
        self.assertTrue(res1.authorized)

        # Second authorization (replay) must fail closed
        with self.assertRaises(DesktopTokenReplayError):
            self.gate.authorize(req)

    def test_replay_on_already_executed_approval_store_action_rejected(self) -> None:
        """Verify action ID already marked EXECUTED in ApprovalStore cannot be reauthorized."""
        req = DesktopActionRequest(
            action_type=DesktopActionType.APP_LAUNCH,
            target="gnome-terminal",
            is_sensitive=True,
        )
        act_id = self.gate.register_action(req)
        req.action_id = act_id

        # Mark action as executed in store
        self.approval_store.update_status(act_id, STATUS_EXECUTED)

        # Mint a fresh token pointing to the executed action
        fresh_token = create_test_token(
            permission_mgr=self.perm_mgr,
            action_id=act_id,
            action_type=DesktopActionType.APP_LAUNCH.value,
            target="gnome-terminal",
        )
        req.auth_token = fresh_token

        with self.assertRaises(DesktopTokenReplayError):
            self.gate.authorize(req)

    # =========================================================================
    # 3. Expiration Enforcement
    # =========================================================================

    def test_expired_token_rejected(self) -> None:
        """Verify an expired token raises DesktopTokenExpiredError."""
        req = DesktopActionRequest(
            action_type=DesktopActionType.APP_LAUNCH,
            target="gnome-terminal",
            is_sensitive=True,
        )
        act_id = self.gate.register_action(req)
        req.action_id = act_id

        past = (datetime.now(timezone.utc) - timedelta(seconds=10)).isoformat()
        sig = self.perm_mgr._sign_token("tok_exp", "app_launch", "gnome-terminal", act_id, past, "cli_interactive")
        expired_token = HumanInteractiveToken(
            token_id="tok_exp",
            action_type="app_launch",
            target="gnome-terminal",
            action_id=act_id,
            expires_at=past,
            source="cli_interactive",
            signature=sig,
        )
        req.auth_token = expired_token

        with self.assertRaises(DesktopTokenExpiredError):
            self.gate.authorize(req)

    # =========================================================================
    # 4. Action Type & Target Binding
    # =========================================================================

    def test_action_type_mismatch_rejected(self) -> None:
        """Verify token minted for 'app_launch' cannot authorize 'keyboard_input'."""
        req = DesktopActionRequest(
            action_type=DesktopActionType.KEYBOARD_INPUT,
            target="gnome-terminal",
            parameters={"text": "sudo reboot"},
        )
        act_id = self.gate.register_action(req)
        req.action_id = act_id

        # Mint token with wrong action_type
        mismatched_tok = create_test_token(
            permission_mgr=self.perm_mgr,
            action_id=act_id,
            action_type="app_launch",
            target="gnome-terminal",
        )
        req.auth_token = mismatched_tok

        with self.assertRaises(DesktopTokenMismatchError):
            self.gate.authorize(req)

    def test_target_mismatch_rejected(self) -> None:
        """Verify token minted for target 'gedit' cannot authorize 'gnome-terminal'."""
        req = DesktopActionRequest(
            action_type=DesktopActionType.APP_LAUNCH,
            target="gnome-terminal",
            is_sensitive=True,
        )
        act_id = self.gate.register_action(req)
        req.action_id = act_id

        token_for_gedit = create_test_token(
            permission_mgr=self.perm_mgr,
            action_id=act_id,
            action_type="app_launch",
            target="gedit",
        )
        req.auth_token = token_for_gedit

        with self.assertRaises(DesktopTokenMismatchError):
            self.gate.authorize(req)

    def test_app_launch_target_normalized_matching(self) -> None:
        """Verify token for 'gnome-terminal' authorizes full binary path '/usr/bin/gnome-terminal'."""
        req = DesktopActionRequest(
            action_type=DesktopActionType.APP_LAUNCH,
            target="/usr/bin/gnome-terminal",
            is_sensitive=True,
        )
        act_id = self.gate.register_action(req)
        req.action_id = act_id

        token = create_test_token(
            permission_mgr=self.perm_mgr,
            action_id=act_id,
            action_type="app_launch",
            target="gnome-terminal",
        )
        req.auth_token = token

        result = self.gate.authorize(req)
        self.assertTrue(result.authorized)

    # =========================================================================
    # 5. Parameter Integrity & Tampering Detection
    # =========================================================================

    def test_parameter_tampering_rejected(self) -> None:
        """Verify modifying parameters after action registration raises DesktopParameterTamperingError."""
        original_params = {"text": "Safe message to type"}
        req = DesktopActionRequest(
            action_type=DesktopActionType.KEYBOARD_INPUT,
            target="gedit",
            parameters=original_params,
        )
        act_id = self.gate.register_action(req)
        req.action_id = act_id

        token = create_test_token(
            permission_mgr=self.perm_mgr,
            action_id=act_id,
            action_type=DesktopActionType.KEYBOARD_INPUT.value,
            target="gedit",
        )
        req.auth_token = token

        # Malicious caller modifies parameters in-place after approval
        req.parameters = {"text": "rm -rf / --no-preserve-root"}

        with self.assertRaises(DesktopParameterTamperingError):
            self.gate.authorize(req)

    def test_canonical_fingerprint_deterministic_and_order_independent(self) -> None:
        """Verify parameter fingerprint is identical regardless of dictionary key insertion order."""
        params_1 = {"x": 100, "y": 200, "button": "left"}
        params_2 = {"button": "left", "y": 200, "x": 100}

        fp1 = self.gate.compute_parameter_fingerprint(DesktopActionType.MOUSE_INPUT, "window_1", params_1)
        fp2 = self.gate.compute_parameter_fingerprint(DesktopActionType.MOUSE_INPUT, "window_1", params_2)
        self.assertEqual(fp1, fp2)

        # Different parameter value changes fingerprint
        fp3 = self.gate.compute_parameter_fingerprint(DesktopActionType.MOUSE_INPUT, "window_1", {"x": 101, "y": 200, "button": "left"})
        self.assertNotEqual(fp1, fp3)

    # =========================================================================
    # 6. Strict Rejection of Boolean Bypasses
    # =========================================================================

    def test_caller_boolean_confirm_strictly_rejected(self) -> None:
        """Verify passing confirm=True raises BooleanConfirmationRejectedError."""
        req = DesktopActionRequest(
            action_type=DesktopActionType.KEYBOARD_INPUT,
            target="terminal",
            parameters={"text": "hello"},
        )
        with self.assertRaises(BooleanConfirmationRejectedError):
            self.gate.authorize(req, confirm=True)

    def test_caller_boolean_kwargs_strictly_rejected(self) -> None:
        """Verify passing explicit_confirm, force, or bypass booleans raises BooleanConfirmationRejectedError."""
        req = DesktopActionRequest(
            action_type=DesktopActionType.APP_LAUNCH,
            target="gnome-terminal",
            is_sensitive=True,
        )
        for bad_kwarg in ({"explicit_confirm": True}, {"force": True}, {"bypass": True}, {"confirmed": True}):
            with self.assertRaises(BooleanConfirmationRejectedError):
                self.gate.authorize(req, **bad_kwarg)

    def test_auth_token_boolean_strictly_rejected(self) -> None:
        """Verify setting auth_token=True raises BooleanConfirmationRejectedError."""
        req = DesktopActionRequest(
            action_type=DesktopActionType.KEYBOARD_INPUT,
            target="terminal",
            auth_token=True,
        )
        with self.assertRaises(BooleanConfirmationRejectedError):
            self.gate.authorize(req)

        req_false = DesktopActionRequest(
            action_type=DesktopActionType.KEYBOARD_INPUT,
            target="terminal",
            auth_token=False,
        )
        with self.assertRaises(BooleanConfirmationRejectedError):
            self.gate.authorize(req_false)

    # =========================================================================
    # 7. Token Presence and Provenance Checks
    # =========================================================================

    def test_missing_token_on_gated_action_raises_token_required_error(self) -> None:
        """Verify missing auth_token on gated actions raises DesktopTokenRequiredError."""
        gated_requests = [
            DesktopActionRequest(action_type=DesktopActionType.KEYBOARD_INPUT, target="gedit"),
            DesktopActionRequest(action_type=DesktopActionType.MOUSE_INPUT, target="window"),
            DesktopActionRequest(action_type=DesktopActionType.WINDOW_CLOSE, target="window"),
            DesktopActionRequest(action_type=DesktopActionType.SYSTEM_SETTING, target="gnome"),
            DesktopActionRequest(action_type=DesktopActionType.APP_LAUNCH, target="gnome-terminal", is_sensitive=True),
        ]
        for req in gated_requests:
            with self.assertRaises(DesktopTokenRequiredError):
                self.gate.authorize(req)

    def test_invalid_token_type_raises_authorization_error(self) -> None:
        """Verify passing an arbitrary object as auth_token raises DesktopAuthorizationError."""
        req = DesktopActionRequest(
            action_type=DesktopActionType.KEYBOARD_INPUT,
            target="gedit",
            auth_token="arbitrary_string_not_token",
        )
        with self.assertRaises(DesktopAuthorizationError):
            self.gate.authorize(req)

    def test_tampered_token_signature_raises_authorization_error(self) -> None:
        """Verify forged or tampered token signature raises DesktopAuthorizationError."""
        req = DesktopActionRequest(
            action_type=DesktopActionType.KEYBOARD_INPUT,
            target="gedit",
        )
        act_id = self.gate.register_action(req)
        req.action_id = act_id

        valid_token = create_test_token(
            permission_mgr=self.perm_mgr,
            action_id=act_id,
            action_type=DesktopActionType.KEYBOARD_INPUT.value,
            target="gedit",
        )
        # Tamper with signature
        tampered_token = HumanInteractiveToken(
            token_id=valid_token.token_id,
            action_type=valid_token.action_type,
            target=valid_token.target,
            action_id=valid_token.action_id,
            expires_at=valid_token.expires_at,
            source=valid_token.source,
            signature="tampered_bad_signature_000000000000000000000000",
        )
        req.auth_token = tampered_token

        with self.assertRaises(DesktopAuthorizationError):
            self.gate.authorize(req)

    # =========================================================================
    # 8. Non-Sensitive Actions (Auto-permitted)
    # =========================================================================

    def test_non_sensitive_action_permitted_without_token(self) -> None:
        """Verify non-sensitive application launches pass authorization without token."""
        req = DesktopActionRequest(
            action_type=DesktopActionType.APP_LAUNCH,
            target="gnome-calculator",
            is_sensitive=False,
        )
        self.assertFalse(self.gate.is_authorization_required(req))
        result = self.gate.authorize(req)
        self.assertTrue(result.authorized)
        self.assertIsNone(result.token_id)

    # =========================================================================
    # 9. Prepared Gated Action Boundaries (Substage 10.3)
    # =========================================================================

    def test_prepare_keyboard_input_authorizes_without_injecting(self) -> None:
        """Verify prepare_keyboard_input validates authorization without injecting events."""
        req = DesktopActionRequest(
            action_type=DesktopActionType.KEYBOARD_INPUT,
            target="gedit",
            parameters={"text": "Ready to type"},
        )
        act_id = self.gate.register_action(req)
        token = create_test_token(
            permission_mgr=self.perm_mgr,
            action_id=act_id,
            action_type="keyboard_input",
            target="gedit",
        )
        req.auth_token = token

        prepared = self.gate.prepare_keyboard_input(req)
        self.assertEqual(prepared, req)

    def test_prepare_mouse_input_authorizes_without_injecting(self) -> None:
        """Verify prepare_mouse_input validates authorization without injecting events."""
        req = DesktopActionRequest(
            action_type=DesktopActionType.MOUSE_INPUT,
            target="calc_window",
            parameters={"x": 150, "y": 250, "button": "left"},
        )
        act_id = self.gate.register_action(req)
        token = create_test_token(
            permission_mgr=self.perm_mgr,
            action_id=act_id,
            action_type="mouse_input",
            target="calc_window",
        )
        req.auth_token = token

        prepared = self.gate.prepare_mouse_input(req)
        self.assertEqual(prepared, req)

    def test_prepare_window_action_enforces_wayland_restrictions(self) -> None:
        """Verify attempting window move or resize raises WaylandUnsupportedOperationError."""
        for op in ("move", "resize", "minimize", "maximize"):
            req = DesktopActionRequest(
                action_type=DesktopActionType.WINDOW_INTERACT,
                target="gedit_window",
                parameters={"operation": op, "x": 100, "y": 100},
            )
            act_id = self.gate.register_action(req)
            token = create_test_token(
                permission_mgr=self.perm_mgr,
                action_id=act_id,
                action_type="window_interact",
                target="gedit_window",
            )
            req.auth_token = token

            with self.assertRaises(WaylandUnsupportedOperationError):
                self.gate.prepare_window_action(req)

    # =========================================================================
    # 10. Integration with SafeAppLauncher
    # =========================================================================

    def test_launcher_rejects_boolean_confirm(self) -> None:
        """Verify calling launcher.launch with confirm=True raises BooleanConfirmationRejectedError."""
        req = AppLaunchRequest(app_id=str(self.fake_terminal))
        with self.assertRaises(BooleanConfirmationRejectedError):
            self.launcher.launch(req, confirm=True)

    def test_launcher_rejects_boolean_auth_token(self) -> None:
        """Verify AppLaunchRequest with auth_token=True raises BooleanConfirmationRejectedError."""
        req = AppLaunchRequest(app_id=str(self.fake_terminal), auth_token=True)
        with self.assertRaises(BooleanConfirmationRejectedError):
            self.launcher.launch(req)

    def test_launcher_authorizes_sensitive_launch_with_valid_token(self) -> None:
        """Verify SafeAppLauncher validates sensitive launch when valid token provided to gate."""
        req_auth = DesktopActionRequest(
            action_type=DesktopActionType.APP_LAUNCH,
            target=str(self.fake_terminal),
            is_sensitive=True,
        )
        act_id = self.gate.register_action(req_auth)

        token = create_test_token(
            permission_mgr=self.perm_mgr,
            action_id=act_id,
            action_type="app_launch",
            target=str(self.fake_terminal),
        )

        launch_req = AppLaunchRequest(
            app_id=str(self.fake_terminal),
            auth_token=token,
        )
        result = self.launcher.launch(launch_req)
        self.assertTrue(result.success)
        self.assertEqual(result.status, "deferred")  # Substage 10.2 deferred execution preserved

    def test_launcher_rejects_replayed_token_via_gate(self) -> None:
        """Verify SafeAppLauncher rejects an already consumed token."""
        req_auth = DesktopActionRequest(
            action_type=DesktopActionType.APP_LAUNCH,
            target=str(self.fake_terminal),
            is_sensitive=True,
        )
        act_id = self.gate.register_action(req_auth)

        token = create_test_token(
            permission_mgr=self.perm_mgr,
            action_id=act_id,
            action_type="app_launch",
            target=str(self.fake_terminal),
        )

        launch_req = AppLaunchRequest(
            app_id=str(self.fake_terminal),
            auth_token=token,
        )
        # First launch succeeds (deferred)
        res1 = self.launcher.launch(launch_req)
        self.assertTrue(res1.success)

        # Second launch with same token fails replay check
        with self.assertRaises(DesktopTokenReplayError):
            self.launcher.launch(launch_req)

    # =========================================================================
    # 11. Concurrent Race Condition Protection
    # =========================================================================

    def test_concurrent_token_consumption_race_condition_protection(self) -> None:
        """Verify multiple threads competing for the same single-use token: exactly one succeeds."""
        req = DesktopActionRequest(
            action_type=DesktopActionType.KEYBOARD_INPUT,
            target="gedit",
            parameters={"text": "Concurrent test"},
        )
        act_id = self.gate.register_action(req)
        req.action_id = act_id

        token = create_test_token(
            permission_mgr=self.perm_mgr,
            action_id=act_id,
            action_type="keyboard_input",
            target="gedit",
        )
        req.auth_token = token

        success_count = 0
        replay_count = 0

        def _attempt_auth():
            nonlocal success_count, replay_count
            try:
                res = self.gate.authorize(req)
                if res.authorized:
                    success_count += 1
            except DesktopTokenReplayError:
                replay_count += 1

        with ThreadPoolExecutor(max_workers=5) as executor:
            futures = [executor.submit(_attempt_auth) for _ in range(5)]
            for f in futures:
                f.result()

        # Exactly 1 thread must succeed, and exactly 4 threads must catch replay rejection
        self.assertEqual(success_count, 1)
        self.assertEqual(replay_count, 4)

    # =========================================================================
    # 12. Credential Sanitization in Logging
    # =========================================================================

    def test_credential_stripper_applied_to_audit_logs(self) -> None:
        """Verify credentials in request target or description are stripped in logs."""
        sensitive_key = "sk-proj-12345678901234567890abcdef"
        req = DesktopActionRequest(
            action_type=DesktopActionType.KEYBOARD_INPUT,
            target=f"window_with_key_{sensitive_key}",
            description=f"Action involving secret {sensitive_key}",
        )
        with patch("openjarvis.desktop.permissions.logger.info") as mock_log:
            self.gate.register_action(req)
            # Verify logger was called without exposing the sensitive key
            for call_args in mock_log.call_args_list:
                log_message = str(call_args)
                self.assertNotIn(sensitive_key, log_message)


if __name__ == "__main__":
    unittest.main()
