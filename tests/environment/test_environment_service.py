"""Unit and security tests for EnvironmentService in Stage 11.2."""

from __future__ import annotations

import os
import shutil
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import MagicMock, patch

from openjarvis.automation.permissions import PermissionManager
from openjarvis.environment.mock_provider import MockEnvironmentProvider
from openjarvis.environment.models import (
    BooleanConfirmationRejectedError,
    Device,
    DeviceActionRequest,
    DeviceActionResult,
    DeviceActionType,
    DeviceAvailability,
    DeviceCapability,
    DeviceCategory,
    DeviceOfflineError,
    DeviceState,
    DeviceVerificationError,
    EnvironmentAuthorizationError,
    EnvironmentParameterTamperingError,
    EnvironmentTokenExpiredError,
    EnvironmentTokenMismatchError,
    EnvironmentTokenReplayError,
    EnvironmentTokenRequiredError,
    InvalidDeviceDataError,
    ProviderUnavailableError,
    RoomInfo,
    UnsupportedDeviceActionError,
)
from openjarvis.environment.permissions import EnvironmentAuthorizationGate
from openjarvis.environment.registry import DeviceRegistry
from openjarvis.environment.service import EnvironmentService
from openjarvis.tools.approval_store import ApprovalStore
from tests.test_token_helper import create_test_token


class TestEnvironmentService(unittest.TestCase):
    """Test environment service coordination, validation, credential redaction, and queries."""

    def setUp(self) -> None:
        self.mock_provider = MockEnvironmentProvider()
        self.registry = DeviceRegistry()
        self.service = EnvironmentService(
            providers=[self.mock_provider],
            registry=self.registry,
            auto_sync=True,
        )

    def test_initial_sync_populates_registry(self) -> None:
        """Verify initialization automatically synchronizes devices from provider into registry."""
        stats = self.registry.get_stats()
        self.assertGreaterEqual(stats["total_devices"], 7)
        self.assertGreaterEqual(stats["total_rooms"], 5)

        bedroom_light = self.service.get_device("light.bedroom")
        self.assertEqual(bedroom_light.name, "Bedroom Ceiling Light")
        self.assertTrue(bedroom_light.state.is_on)

    def test_non_root_guard_enforced(self) -> None:
        """Verify non-root execution check raises PermissionError if running as root."""
        with patch("openjarvis.security.root_check.is_root_uid", return_value=True):
            with self.assertRaises(PermissionError):
                EnvironmentService()

    def test_credential_stripping_in_metadata_and_attributes(self) -> None:
        """Verify credentials and secret tokens are stripped from device metadata and attributes."""
        leaky_provider = MockEnvironmentProvider(provider_id="leaky_prov")
        # Add a device containing raw credentials in attributes and metadata
        leaky_device = Device(
            device_id="sensor.leaky",
            name="Sensor with secret=sk-ant-api03-secret12345678901234567890",
            category=DeviceCategory.GENERIC_SENSOR,
            metadata={
                "api_key": "sk-ant-api03-abcdef12345678901234567890",
                "normal_field": "safe_value",
            },
            state=DeviceState(
                attributes={"db_uri": "postgres://user:super_secret_password@localhost/db"}
            ),
        )
        leaky_provider._devices["sensor.leaky"] = leaky_device

        service = EnvironmentService(providers=[leaky_provider], auto_sync=True)
        synced = service.get_device("sensor.leaky")

        self.assertNotIn("sk-ant-", synced.name)
        self.assertNotIn("sk-ant-", synced.metadata.get("api_key", ""))
        self.assertEqual(synced.metadata.get("normal_field"), "safe_value")
        self.assertNotIn("super_secret_password", str(synced.state.attributes))

    def test_provider_data_validation(self) -> None:
        """Verify malformed or invalid device data is rejected by validator."""
        # Test empty device_id in validation
        dev = Device(device_id="valid_id", name="Valid Name", category=DeviceCategory.LIGHT)
        dev.device_id = ""
        with self.assertRaises(InvalidDeviceDataError):
            self.service._validate_device(dev)

        # Test empty name in validation
        dev2 = Device(device_id="valid_id2", name="Valid Name", category=DeviceCategory.LIGHT)
        dev2.name = "   "
        with self.assertRaises(InvalidDeviceDataError):
            self.service._validate_device(dev2)

        # Confirm model post_init catches invalid bounds at initialization
        with self.assertRaises(InvalidDeviceDataError):
            DeviceState(current_temperature=999.0)
        with self.assertRaises(InvalidDeviceDataError):
            DeviceState(brightness=150)

    def test_graceful_handling_of_provider_failures(self) -> None:
        """Verify service handles provider timeout and unavailable states gracefully."""
        unavail_prov = MockEnvironmentProvider(
            provider_id="offline_prov", simulate_unavailable=True
        )
        service = EnvironmentService(providers=[unavail_prov], auto_sync=False)

        # Sync should not crash; reports provider error in return metrics
        metrics = service.sync_all_providers()
        self.assertIn("offline_prov", metrics["provider_errors"])
        self.assertEqual(metrics["successful_syncs"], 0)

    def test_natural_language_queries(self) -> None:
        """Verify natural language answering for common queries addressing boss."""
        # 1. Connected devices list
        res_list = self.service.answer_query("List my connected devices")
        self.assertIn("boss", res_list.lower())
        self.assertIn("Bedroom Ceiling Light", res_list)

        # 2. Light status queries
        res_light_on = self.service.answer_query("Are the bedroom lights on?")
        self.assertIn("boss", res_light_on.lower())
        self.assertIn("on", res_light_on.lower())
        self.assertIn("80%", res_light_on)

        res_kitchen_light = self.service.answer_query("Is the kitchen light on?")
        self.assertIn("off", res_kitchen_light.lower())

        # 3. Temperature & Climate queries
        res_bed_temp = self.service.answer_query("What's the temperature in my room?")
        self.assertIn("boss", res_bed_temp.lower())
        self.assertIn("21", res_bed_temp)

        res_living_temp = self.service.answer_query("What's the living room temperature?")
        self.assertIn("23.5", res_living_temp)
        self.assertIn("45", res_living_temp)

        # 4. Motion sensor queries
        res_motion = self.service.answer_query("Show me all motion sensors")
        self.assertIn("boss", res_motion.lower())
        self.assertIn("motion", res_motion.lower())

        res_hallway_motion = self.service.answer_query("Any motion in the hallway?")
        self.assertIn("motion detected", res_hallway_motion.lower())

        # 5. Door / Window Contact queries
        res_front_door = self.service.answer_query("Is the front door sensor showing open or closed?")
        self.assertIn("boss", res_front_door.lower())
        self.assertIn("closed", res_front_door.lower())

        res_balcony_door = self.service.answer_query("Is the balcony door open?")
        self.assertIn("open", res_balcony_door.lower())

        # 6. Notice that state-changing control queries require human authorization
        res_control = self.service.answer_query("Turn off the bedroom lights")
        self.assertIn("boss", res_control.lower())
        self.assertIn("authorization", res_control.lower())


class TestEnvironmentServiceActionExecution(unittest.TestCase):
    """Test authorized state execution, verification, and gate enforcement in EnvironmentService."""

    def setUp(self) -> None:
        self.temp_dir = tempfile.mkdtemp(prefix="tom_env_service_test_")
        self.db_path = os.path.join(self.temp_dir, "approvals.db")
        self.approval_store = ApprovalStore(db_path=self.db_path)
        self.perm_mgr = PermissionManager(approval_store=self.approval_store)
        self.auth_gate = EnvironmentAuthorizationGate(
            permission_manager=self.perm_mgr,
            approval_store=self.approval_store,
        )
        self.mock_provider = MockEnvironmentProvider()
        self.registry = DeviceRegistry()
        self.service = EnvironmentService(
            providers=[self.mock_provider],
            registry=self.registry,
            auth_gate=self.auth_gate,
            auto_sync=True,
        )

    def tearDown(self) -> None:
        self.approval_store.close()
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_authorized_turn_off_and_turn_on(self) -> None:
        """Verify authorized turn_off and turn_on update state and pass verification."""
        # 1. Turn off bedroom light
        req_off = DeviceActionRequest(
            device_id="light.bedroom",
            action_type="turn_off",
            parameters={},
            description="Turn off bedroom light",
        )
        action_id_off = self.auth_gate.register_action(req_off)
        token_off = create_test_token(
            self.perm_mgr,
            action_id=action_id_off,
            action_type="turn_off",
            target="light.bedroom",
        )

        res_off = self.service.execute_device_action(
            device_id="light.bedroom",
            action_type="turn_off",
            auth_token=token_off,
            action_id=action_id_off,
        )
        self.assertTrue(res_off.success)
        self.assertTrue(res_off.verified)
        self.assertFalse(res_off.after_state["is_on"])

        # 2. Turn back on bedroom light
        req_on = DeviceActionRequest(
            device_id="light.bedroom",
            action_type="turn_on",
            parameters={},
            description="Turn on bedroom light",
        )
        action_id_on = self.auth_gate.register_action(req_on)
        token_on = create_test_token(
            self.perm_mgr,
            action_id=action_id_on,
            action_type="turn_on",
            target="light.bedroom",
        )

        res_on = self.service.execute_device_action(
            device_id="light.bedroom",
            action_type="turn_on",
            auth_token=token_on,
            action_id=action_id_on,
        )
        self.assertTrue(res_on.success)
        self.assertTrue(res_on.verified)
        self.assertTrue(res_on.after_state["is_on"])

    def test_authorized_set_brightness(self) -> None:
        """Verify authorized set_brightness updates brightness and verifies state."""
        params = {"brightness": 40}
        req = DeviceActionRequest(
            device_id="light.bedroom",
            action_type="set_brightness",
            parameters=params,
            description="Set bedroom brightness to 40",
        )
        action_id = self.auth_gate.register_action(req)
        token = create_test_token(
            self.perm_mgr,
            action_id=action_id,
            action_type="set_brightness",
            target="light.bedroom",
        )

        res = self.service.execute_device_action(
            device_id="light.bedroom",
            action_type="set_brightness",
            params=params,
            auth_token=token,
            action_id=action_id,
        )
        self.assertTrue(res.success)
        self.assertTrue(res.verified)
        self.assertEqual(res.after_state["brightness"], 40)
        self.assertTrue(res.after_state["is_on"])

    def test_missing_token_raises_token_required_error(self) -> None:
        """Verify executing an action without an auth_token strictly fails closed."""
        with self.assertRaises(EnvironmentTokenRequiredError):
            self.service.execute_device_action("light.bedroom", "turn_off")

    def test_boolean_confirmation_flags_rejected(self) -> None:
        """Verify boolean confirmation flags are rejected with BooleanConfirmationRejectedError."""
        # confirm=True
        with self.assertRaises(BooleanConfirmationRejectedError):
            self.service.execute_device_action(
                "light.bedroom", "turn_off", confirm=True
            )

        # auth_token=True
        with self.assertRaises(BooleanConfirmationRejectedError):
            self.service.execute_device_action(
                "light.bedroom", "turn_off", auth_token=True
            )

        # force=True
        with self.assertRaises(BooleanConfirmationRejectedError):
            self.service.execute_device_action(
                "light.bedroom", "turn_off", force=True
            )

    def test_expired_token_raises_token_expired_error(self) -> None:
        """Verify expired token raises EnvironmentTokenExpiredError."""
        req = DeviceActionRequest(
            device_id="light.bedroom",
            action_type="turn_off",
            description="Turn off bedroom light",
        )
        action_id = self.auth_gate.register_action(req)
        # Mint token that is already expired (ttl_seconds=-5)
        expired_token = create_test_token(
            self.perm_mgr,
            action_id=action_id,
            action_type="turn_off",
            target="light.bedroom",
            ttl_seconds=-5,
        )

        with self.assertRaises(EnvironmentTokenExpiredError):
            self.service.execute_device_action(
                "light.bedroom",
                "turn_off",
                auth_token=expired_token,
                action_id=action_id,
            )

    def test_token_mismatch_raises_token_mismatch_error(self) -> None:
        """Verify token issued for device A cannot be used on device B."""
        req = DeviceActionRequest(
            device_id="light.bedroom",
            action_type="turn_off",
            description="Turn off bedroom light",
        )
        action_id = self.auth_gate.register_action(req)
        token = create_test_token(
            self.perm_mgr,
            action_id=action_id,
            action_type="turn_off",
            target="light.bedroom",
        )

        # Attempt to use bedroom token to control kitchen light
        with self.assertRaises(EnvironmentTokenMismatchError):
            self.service.execute_device_action(
                "light.kitchen",
                "turn_off",
                auth_token=token,
                action_id=action_id,
            )

        # Attempt to use turn_off token to perform set_brightness
        with self.assertRaises(EnvironmentTokenMismatchError):
            self.service.execute_device_action(
                "light.bedroom",
                "set_brightness",
                params={"brightness": 50},
                auth_token=token,
                action_id=action_id,
            )

    def test_parameter_tampering_raises_tampering_error(self) -> None:
        """Verify changing action parameters after authorization raises EnvironmentParameterTamperingError."""
        # Registered with brightness=30
        req = DeviceActionRequest(
            device_id="light.bedroom",
            action_type="set_brightness",
            parameters={"brightness": 30},
            description="Set brightness to 30",
        )
        action_id = self.auth_gate.register_action(req)
        token = create_test_token(
            self.perm_mgr,
            action_id=action_id,
            action_type="set_brightness",
            target="light.bedroom",
        )

        # Attacker tampers parameters to brightness=100
        with self.assertRaises(EnvironmentParameterTamperingError):
            self.service.execute_device_action(
                "light.bedroom",
                "set_brightness",
                params={"brightness": 100},
                auth_token=token,
                action_id=action_id,
            )

    def test_token_replay_rejected(self) -> None:
        """Verify a consumed token cannot be replayed for a second action."""
        req = DeviceActionRequest(
            device_id="light.bedroom",
            action_type="turn_off",
            description="Turn off bedroom light",
        )
        action_id = self.auth_gate.register_action(req)
        token = create_test_token(
            self.perm_mgr,
            action_id=action_id,
            action_type="turn_off",
            target="light.bedroom",
        )

        # First execution succeeds
        res = self.service.execute_device_action(
            "light.bedroom", "turn_off", auth_token=token, action_id=action_id
        )
        self.assertTrue(res.success)

        # Replay attempt fails closed
        with self.assertRaises(EnvironmentTokenReplayError):
            self.service.execute_device_action(
                "light.bedroom", "turn_off", auth_token=token, action_id=action_id
            )

    def test_concurrent_token_consumption_is_thread_safe(self) -> None:
        """Verify concurrent attempts to consume a single token result in exactly one execution."""
        req = DeviceActionRequest(
            device_id="light.kitchen",
            action_type="turn_on",
            description="Turn on kitchen light",
        )
        action_id = self.auth_gate.register_action(req)
        token = create_test_token(
            self.perm_mgr,
            action_id=action_id,
            action_type="turn_on",
            target="light.kitchen",
        )

        successes = []
        errors = []

        def worker() -> None:
            try:
                res = self.service.execute_device_action(
                    "light.kitchen", "turn_on", auth_token=token, action_id=action_id
                )
                successes.append(res)
            except EnvironmentTokenReplayError as re:
                errors.append(re)

        with ThreadPoolExecutor(max_workers=5) as executor:
            futures = [executor.submit(worker) for _ in range(5)]
            for f in futures:
                f.result()

        self.assertEqual(len(successes), 1)
        self.assertEqual(len(errors), 4)

    def test_offline_device_control_rejected(self) -> None:
        """Verify attempting action on offline device raises DeviceOfflineError."""
        # Create an offline light in registry
        offline_light = Device(
            device_id="light.attic",
            name="Attic Light",
            category=DeviceCategory.LIGHT,
            availability=DeviceAvailability.OFFLINE,
            provider_id="mock_provider",
        )
        self.service.registry.register_device(offline_light)

        req = DeviceActionRequest(
            device_id="light.attic",
            action_type="turn_on",
            description="Turn on attic light",
        )
        action_id = self.auth_gate.register_action(req)
        token = create_test_token(
            self.perm_mgr,
            action_id=action_id,
            action_type="turn_on",
            target="light.attic",
        )

        with self.assertRaises(DeviceOfflineError):
            self.service.execute_device_action(
                "light.attic", "turn_on", auth_token=token, action_id=action_id
            )

    def test_unsupported_device_category_rejected(self) -> None:
        """Verify attempting to control a sensor device raises UnsupportedDeviceActionError."""
        req = DeviceActionRequest(
            device_id="binary_sensor.front_door",
            action_type="turn_on",
            description="Turn on front door",
        )
        action_id = self.auth_gate.register_action(req)
        token = create_test_token(
            self.perm_mgr,
            action_id=action_id,
            action_type="turn_on",
            target="binary_sensor.front_door",
        )

        with self.assertRaises(UnsupportedDeviceActionError):
            self.service.execute_device_action(
                "binary_sensor.front_door", "turn_on", auth_token=token, action_id=action_id
            )

    def test_post_action_verification_failure(self) -> None:
        """Verify that failure of provider to reach expected state raises DeviceVerificationError."""
        # Monkey patch provider.execute_action to do nothing (no-op)
        with patch.object(self.mock_provider, "execute_action") as mock_exec:
            mock_exec.return_value = self.service.get_device("light.bedroom").state

            req = DeviceActionRequest(
                device_id="light.bedroom",
                action_type="turn_off",
                description="Turn off bedroom light",
            )
            action_id = self.auth_gate.register_action(req)
            token = create_test_token(
                self.perm_mgr,
                action_id=action_id,
                action_type="turn_off",
                target="light.bedroom",
            )

            with self.assertRaises(DeviceVerificationError):
                self.service.execute_device_action(
                    "light.bedroom", "turn_off", auth_token=token, action_id=action_id
                )


if __name__ == "__main__":
    unittest.main()
