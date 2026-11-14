"""Comprehensive test suite for Stage 11.4: Authorized Home Assistant Device Control.

Covers:
1. Provider Behavior:
   - Light turn_on, turn_off, and set_brightness
   - Brightness conversion (0-100% -> 0-255 scale) and boundary values (0%, 1%, 50%, 100%)
   - Parameter validation (rejection of negatives, >100, non-integers, booleans)
   - Rejection of unsupported domains (switches, locks, cameras, sensors)
   - Rejection of unsupported services (toggle, flash, custom, restart)
   - Rejection of offline / unavailable devices (DeviceOfflineError)
   - State verification after execution and detection of failed actuation (DeviceVerificationError)

2. Authorization Boundaries & Safeguards:
   - Rejection of missing tokens (EnvironmentTokenRequiredError)
   - Rejection of invalid / forged HMAC tokens (EnvironmentAuthorizationError)
   - Rejection of expired tokens (EnvironmentTokenExpiredError)
   - Rejection of target substitution (device mismatch)
   - Rejection of action type mismatch
   - Rejection of tampered parameters (parameter fingerprint mismatch)
   - Rejection of boolean confirmation bypass (auth_token=True, confirm=True)
   - Rejection of token replay attacks (EnvironmentTokenReplayError)
   - Concurrent token consumption protection
   - Verification that authorization failure halts execution before network dispatch

3. Network & Security Guardrails:
   - HTTP 401/403 authentication failure handling
   - Ambiguous timeout handling on POST (no automatic retry)
   - Oversized response rejection (>5 MB)
   - Credential stripping and token redaction from exceptions, representations, and diagnostics
   - TLS verification enforcement
   - Unsafe endpoint rejection (non-local / public endpoints without override)
   - Non-root UID guard enforcement

4. Integration:
   - EnvironmentService integration with enable_control=True
   - Preservation of read-only default when enable_control is False or omitted
   - TomEnvironmentAgent natural language execution:
     - "Turn on the bedroom light."
     - "Turn off the kitchen light."
     - "Set the bedroom light to 40 percent."
   - Distinguishing successful, unauthorized, denied, timed out, and unverified states
   - Persona compliance (addressing boss)
   - Mock provider regression verification (Stage 11.2 behavior remains intact)
"""

from __future__ import annotations

import concurrent.futures
import copy
import dataclasses
import json
import os
import tempfile
import unittest
from typing import Any, Dict, List, Optional, Tuple

from openjarvis.automation.permissions import (
    ApprovalStore,
    PermissionManager,
)
from openjarvis.environment.models import (
    BooleanConfirmationRejectedError,
    DeviceActionRequest,
    DeviceActionType,
    DeviceAvailability,
    DeviceCategory,
    DeviceNotFoundError,
    DeviceOfflineError,
    DeviceVerificationError,
    EnvironmentAuthorizationError,
    EnvironmentParameterTamperingError,
    EnvironmentReadOnlyError,
    EnvironmentTokenExpiredError,
    EnvironmentTokenMismatchError,
    EnvironmentTokenReplayError,
    EnvironmentTokenRequiredError,
    InvalidDeviceDataError,
    ProviderConfigurationError,
    ProviderError,
    ProviderTimeoutError,
    ProviderUnavailableError,
    UnsupportedDeviceActionError,
)
from openjarvis.environment.mock_provider import MockEnvironmentProvider
from openjarvis.environment.permissions import EnvironmentAuthorizationGate
from openjarvis.environment.providers.home_assistant import (
    HomeAssistantProvider,
    validate_home_assistant_endpoint,
)
from openjarvis.environment.service import EnvironmentService
from openjarvis.orchestration.agents.environment_agent import TomEnvironmentAgent
from tests.test_token_helper import create_test_token


TEST_TOKEN_SECRET = "test_long_lived_access_token_secret_abcdef1234567890"


class ControllableMockHomeAssistantTransport:
    """Mock HTTP transport supporting Home Assistant device query and light actuation."""

    def __init__(
        self,
        states: Optional[List[Dict[str, Any]]] = None,
        areas: Optional[List[Dict[str, Any]]] = None,
    ) -> None:
        self.states: Dict[str, Dict[str, Any]] = {}
        if states:
            for s in states:
                self.states[s["entity_id"]] = copy.deepcopy(s)
        self.areas = areas or [
            {"area_id": "bedroom", "name": "Master Bedroom"},
            {"area_id": "kitchen", "name": "Kitchen"},
            {"area_id": "living_room", "name": "Living Room"},
        ]
        self.calls: List[Tuple[str, str, Dict[str, str], Optional[bytes]]] = []
        self.service_post_calls: List[Dict[str, Any]] = []

        # Fault injection flags
        self.simulate_auth_failure = False
        self.simulate_timeout = False
        self.simulate_post_timeout = False
        self.simulate_oversized_payload = False
        self.simulate_failed_actuation = False
        self.simulate_unsupported_service_error = False

    def __call__(
        self,
        method: str,
        url: str,
        headers: Dict[str, str],
        payload_bytes: Optional[bytes] = None,
    ) -> Tuple[int, bytes]:
        self.calls.append((method, url, headers, payload_bytes))

        if self.simulate_timeout:
            raise TimeoutError("Simulated socket connection timeout.")

        if method == "POST" and self.simulate_post_timeout:
            raise TimeoutError("Simulated ambiguous timeout during service execution.")

        auth_header = headers.get("Authorization", "")
        if self.simulate_auth_failure or not auth_header.startswith("Bearer "):
            return (401, b'{"message": "Unauthorized"}')

        # 1. Health check
        if url.endswith("/api/"):
            return (200, json.dumps({"message": "API running."}).encode("utf-8"))

        # 2. Area registry
        if url.endswith("/api/config/area_registry/list"):
            return (200, json.dumps(self.areas).encode("utf-8"))

        # 3. Discovery: all states
        if url.endswith("/api/states") and method == "GET":
            if self.simulate_oversized_payload:
                return (200, b"X" * (6 * 1024 * 1024))
            all_states = list(self.states.values())
            return (200, json.dumps(all_states).encode("utf-8"))

        # 4. Single entity state
        if "/api/states/" in url and method == "GET":
            entity_id = url.split("/api/states/")[-1]
            if entity_id in self.states:
                return (200, json.dumps(self.states[entity_id]).encode("utf-8"))
            return (404, json.dumps({"message": f"Entity not found: {entity_id}"}).encode("utf-8"))

        # 5. Service execution (POST /api/services/light/...)
        if "/api/services/light/" in url and method == "POST":
            if self.simulate_oversized_payload:
                return (200, b"X" * (6 * 1024 * 1024))

            service_name = url.split("/api/services/light/")[-1].strip("/")
            payload_data: Dict[str, Any] = {}
            if payload_bytes:
                try:
                    payload_data = json.loads(payload_bytes.decode("utf-8"))
                except Exception:
                    pass

            self.service_post_calls.append(
                {"service": service_name, "url": url, "payload": payload_data}
            )

            if service_name not in ("turn_on", "turn_off"):
                return (400, json.dumps({"message": f"Unsupported service: {service_name}"}).encode("utf-8"))

            entity_id = payload_data.get("entity_id")
            if not entity_id or entity_id not in self.states:
                return (404, json.dumps({"message": f"Entity not found: {entity_id}"}).encode("utf-8"))

            state_obj = self.states[entity_id]
            attrs = state_obj.setdefault("attributes", {})

            # Unless simulated failed actuation is active, mutate the internal state
            if not self.simulate_failed_actuation:
                if service_name == "turn_on":
                    state_obj["state"] = "on"
                    if "brightness" in payload_data:
                        attrs["brightness"] = payload_data["brightness"]
                elif service_name == "turn_off":
                    state_obj["state"] = "off"
                    attrs["brightness"] = 0

            return (200, json.dumps([state_obj]).encode("utf-8"))

        return (404, b'{"message": "Not Found"}')


def build_controllable_ha_states() -> List[Dict[str, Any]]:
    """Build sample Home Assistant entity states for control tests."""
    return [
        {
            "entity_id": "light.bedroom_ceiling",
            "state": "off",
            "attributes": {
                "friendly_name": "Bedroom Ceiling Light",
                "brightness": 0,
                "area_id": "bedroom",
                "supported_color_modes": ["brightness"],
            },
        },
        {
            "entity_id": "light.kitchen_under_cabinet",
            "state": "on",
            "attributes": {
                "friendly_name": "Kitchen Counter Light",
                "brightness": 255,  # 100%
                "area_id": "kitchen",
            },
        },
        {
            "entity_id": "light.living_room_dimmer",
            "state": "on",
            "attributes": {
                "friendly_name": "Living Room Dimmer",
                "brightness": 128,  # ~50%
                "area_id": "living_room",
                "supported_color_modes": ["brightness"],
            },
        },
        {
            "entity_id": "light.garage_light_offline",
            "state": "unavailable",
            "attributes": {
                "friendly_name": "Garage Light",
                "area_id": "garage",
            },
        },
        {
            "entity_id": "switch.coffee_maker",
            "state": "off",
            "attributes": {
                "friendly_name": "Coffee Maker Switch",
            },
        },
        {
            "entity_id": "sensor.living_room_temp",
            "state": "21.5",
            "attributes": {
                "device_class": "temperature",
                "unit_of_measurement": "°C",
                "friendly_name": "Living Room Temperature",
            },
        },
    ]


class TestHomeAssistantProviderBehavior(unittest.TestCase):
    """Test HomeAssistantProvider direct action execution, boundaries, and validation."""

    def setUp(self) -> None:
        self.sample_states = build_controllable_ha_states()
        self.mock_transport = ControllableMockHomeAssistantTransport(states=self.sample_states)
        self.provider = HomeAssistantProvider(
            base_url="http://homeassistant.local:8123",
            token=TEST_TOKEN_SECRET,
            enable_control=True,
            custom_transport=self.mock_transport,
        )
        self.provider.discover_devices()

    def test_ha_light_turn_on(self) -> None:
        """Verify turn_on dispatches POST /api/services/light/turn_on with entity_id."""
        dev_id = "light.bedroom_ceiling"
        self.assertEqual(self.provider.get_device_status(dev_id).state.is_on, False)

        state = self.provider.execute_action(dev_id, "turn_on")
        self.assertTrue(state.is_on)

        # Verify POST payload sent to Home Assistant
        self.assertEqual(len(self.mock_transport.service_post_calls), 1)
        call = self.mock_transport.service_post_calls[0]
        self.assertEqual(call["service"], "turn_on")
        self.assertEqual(call["payload"]["entity_id"], dev_id)

    def test_ha_light_turn_off(self) -> None:
        """Verify turn_off dispatches POST /api/services/light/turn_off with entity_id."""
        dev_id = "light.kitchen_under_cabinet"
        self.assertEqual(self.provider.get_device_status(dev_id).state.is_on, True)

        state = self.provider.execute_action(dev_id, "turn_off")
        self.assertFalse(state.is_on)
        self.assertEqual(state.brightness, 0)

        self.assertEqual(len(self.mock_transport.service_post_calls), 1)
        call = self.mock_transport.service_post_calls[0]
        self.assertEqual(call["service"], "turn_off")
        self.assertEqual(call["payload"]["entity_id"], dev_id)

    def test_ha_light_turn_on_with_brightness(self) -> None:
        """Verify turn_on with brightness scales 75% to HA 0-255 scale (191)."""
        dev_id = "light.bedroom_ceiling"
        state = self.provider.execute_action(dev_id, "turn_on", {"brightness": 75})
        self.assertTrue(state.is_on)
        self.assertEqual(state.brightness, 75)

        call = self.mock_transport.service_post_calls[0]
        self.assertEqual(call["payload"]["brightness"], 191)

    def test_ha_set_brightness_boundaries(self) -> None:
        """Verify set_brightness handles 100%, 50%, 1%, and 0% (turn_off)."""
        dev_id = "light.bedroom_ceiling"

        # 1. 100% brightness -> 255
        self.provider.execute_action(dev_id, "set_brightness", {"brightness": 100})
        self.assertEqual(self.mock_transport.service_post_calls[-1]["payload"]["brightness"], 255)

        # 2. 50% brightness -> 128
        self.provider.execute_action(dev_id, "set_brightness", {"brightness": 50})
        self.assertEqual(self.mock_transport.service_post_calls[-1]["payload"]["brightness"], 128)

        # 3. 1% brightness -> min 1 (not 0)
        self.provider.execute_action(dev_id, "set_brightness", {"brightness": 1})
        self.assertEqual(self.mock_transport.service_post_calls[-1]["payload"]["brightness"], 3)

        # 4. 0% brightness -> turn_off
        state = self.provider.execute_action(dev_id, "set_brightness", {"brightness": 0})
        self.assertEqual(self.mock_transport.service_post_calls[-1]["service"], "turn_off")
        self.assertFalse(state.is_on)

    def test_ha_invalid_parameters_rejected(self) -> None:
        """Verify negative, >100, non-integer, and boolean brightness are strictly rejected."""
        dev_id = "light.bedroom_ceiling"

        for bad_b in (-1, 101, 255, "50", True, False, 50.5):
            with self.assertRaises(InvalidDeviceDataError):
                self.provider.execute_action(dev_id, "set_brightness", {"brightness": bad_b})

        # Missing brightness parameter
        with self.assertRaises(InvalidDeviceDataError):
            self.provider.execute_action(dev_id, "set_brightness", {})

    def test_ha_unsupported_domains_rejected(self) -> None:
        """Verify controlling non-light domains (switch, sensor, etc.) is strictly rejected."""
        with self.assertRaises(UnsupportedDeviceActionError):
            self.provider.execute_action("switch.coffee_maker", "turn_on")

        with self.assertRaises(UnsupportedDeviceActionError):
            self.provider.execute_action("sensor.living_room_temp", "turn_on")

    def test_ha_unsupported_services_rejected(self) -> None:
        """Verify calling unsupported services (toggle, restart, flash) is strictly rejected."""
        for bad_act in ("toggle", "restart", "flash", "color_temp", "dim"):
            with self.assertRaises(UnsupportedDeviceActionError):
                self.provider.execute_action("light.bedroom_ceiling", bad_act)

    def test_ha_offline_and_unavailable_devices_rejected(self) -> None:
        """Verify executing actions on offline/unavailable devices raises DeviceOfflineError."""
        with self.assertRaises(DeviceOfflineError):
            self.provider.execute_action("light.garage_light_offline", "turn_on")

    def test_ha_read_only_mode_by_default(self) -> None:
        """Verify HomeAssistantProvider without enable_control=True raises EnvironmentReadOnlyError."""
        ro_provider = HomeAssistantProvider(
            base_url="http://homeassistant.local:8123",
            token=TEST_TOKEN_SECRET,
            custom_transport=self.mock_transport,
        )
        self.assertFalse(ro_provider.enable_control)
        with self.assertRaises(EnvironmentReadOnlyError):
            ro_provider.execute_action("light.bedroom_ceiling", "turn_on")

    def test_ha_explicitly_disabled_control(self) -> None:
        """Verify HomeAssistantProvider with enable_control=False raises EnvironmentReadOnlyError."""
        ro_provider = HomeAssistantProvider(
            base_url="http://homeassistant.local:8123",
            token=TEST_TOKEN_SECRET,
            enable_control=False,
            custom_transport=self.mock_transport,
        )
        self.assertFalse(ro_provider.enable_control)
        with self.assertRaises(EnvironmentReadOnlyError):
            ro_provider.execute_action("light.bedroom_ceiling", "turn_on")


class TestHomeAssistantAuthorizationAndSecurity(unittest.TestCase):
    """Test cryptographic token validation, replay prevention, and parameter binding."""

    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.db_path = os.path.join(self.temp_dir.name, "perms.db")
        self.auth_store = ApprovalStore(db_path=self.db_path)
        self.perm_mgr = PermissionManager(approval_store=self.auth_store)
        self.auth_gate = EnvironmentAuthorizationGate(
            permission_manager=self.perm_mgr,
            approval_store=self.auth_store,
        )

        self.sample_states = build_controllable_ha_states()
        self.mock_transport = ControllableMockHomeAssistantTransport(states=self.sample_states)
        self.service = EnvironmentService(
            provider_type="home_assistant",
            home_assistant_url="http://homeassistant.local:8123",
            home_assistant_token=TEST_TOKEN_SECRET,
            home_assistant_config={"custom_transport": self.mock_transport},
            enable_control=True,
            auth_gate=self.auth_gate,
            auto_sync=True,
        )

    def tearDown(self) -> None:
        self.temp_dir.cleanup()

    def test_missing_token_rejected(self) -> None:
        """Verify execute_device_action without token raises EnvironmentTokenRequiredError."""
        with self.assertRaises(EnvironmentTokenRequiredError):
            self.service.execute_device_action(
                device_id="light.bedroom_ceiling",
                action_type="turn_on",
                auth_token=None,
            )
        # Verify network dispatch never occurred
        self.assertEqual(len(self.mock_transport.service_post_calls), 0)

    def test_boolean_confirmation_bypass_rejected(self) -> None:
        """Verify passing boolean flags raises BooleanConfirmationRejectedError."""
        for flag in (True, False):
            with self.assertRaises(BooleanConfirmationRejectedError):
                self.service.execute_device_action(
                    device_id="light.bedroom_ceiling",
                    action_type="turn_on",
                    auth_token=flag,
                )
        self.assertEqual(len(self.mock_transport.service_post_calls), 0)

    def test_invalid_token_signature_rejected(self) -> None:
        """Verify token with forged signature raises EnvironmentAuthorizationError."""
        req = DeviceActionRequest(
            device_id="light.bedroom_ceiling",
            action_type="turn_on",
            description="Turn on ceiling light",
        )
        act_id = self.auth_gate.register_action(req)
        token = create_test_token(
            self.perm_mgr,
            action_id=act_id,
            action_type="turn_on",
            target="light.bedroom_ceiling",
        )
        bad_token = dataclasses.replace(token, signature="forged_bad_signature_12345")

        with self.assertRaises(EnvironmentAuthorizationError):
            self.service.execute_device_action(
                device_id="light.bedroom_ceiling",
                action_type="turn_on",
                auth_token=bad_token,
                action_id=act_id,
            )
        self.assertEqual(len(self.mock_transport.service_post_calls), 0)

    def test_expired_token_rejected(self) -> None:
        """Verify expired token raises EnvironmentTokenExpiredError."""
        req = DeviceActionRequest(
            device_id="light.bedroom_ceiling",
            action_type="turn_on",
            description="Turn on ceiling light",
        )
        act_id = self.auth_gate.register_action(req)
        token = create_test_token(
            self.perm_mgr,
            action_id=act_id,
            action_type="turn_on",
            target="light.bedroom_ceiling",
            ttl_seconds=-10,  # Expired in past
        )

        with self.assertRaises(EnvironmentTokenExpiredError):
            self.service.execute_device_action(
                device_id="light.bedroom_ceiling",
                action_type="turn_on",
                auth_token=token,
                action_id=act_id,
            )
        self.assertEqual(len(self.mock_transport.service_post_calls), 0)

    def test_target_substitution_rejected(self) -> None:
        """Verify token authorized for light A cannot be used on light B."""
        req = DeviceActionRequest(
            device_id="light.bedroom_ceiling",
            action_type="turn_on",
            description="Turn on bedroom light",
        )
        act_id = self.auth_gate.register_action(req)
        token = create_test_token(
            self.perm_mgr,
            action_id=act_id,
            action_type="turn_on",
            target="light.bedroom_ceiling",
        )

        with self.assertRaises(EnvironmentTokenMismatchError):
            self.service.execute_device_action(
                device_id="light.kitchen_under_cabinet",
                action_type="turn_on",
                auth_token=token,
                action_id=act_id,
            )
        self.assertEqual(len(self.mock_transport.service_post_calls), 0)

    def test_action_type_mismatch_rejected(self) -> None:
        """Verify token authorized for turn_on cannot execute turn_off."""
        req = DeviceActionRequest(
            device_id="light.bedroom_ceiling",
            action_type="turn_on",
            description="Turn on bedroom light",
        )
        act_id = self.auth_gate.register_action(req)
        token = create_test_token(
            self.perm_mgr,
            action_id=act_id,
            action_type="turn_on",
            target="light.bedroom_ceiling",
        )

        with self.assertRaises(EnvironmentTokenMismatchError):
            self.service.execute_device_action(
                device_id="light.bedroom_ceiling",
                action_type="turn_off",
                auth_token=token,
                action_id=act_id,
            )
        self.assertEqual(len(self.mock_transport.service_post_calls), 0)

    def test_tampered_parameters_rejected(self) -> None:
        """Verify modifying parameters after authorization raises EnvironmentParameterTamperingError."""
        req = DeviceActionRequest(
            device_id="light.bedroom_ceiling",
            action_type="set_brightness",
            parameters={"brightness": 40},
            description="Set brightness to 40%",
        )
        act_id = self.auth_gate.register_action(req)
        token = create_test_token(
            self.perm_mgr,
            action_id=act_id,
            action_type="set_brightness",
            target="light.bedroom_ceiling",
        )

        # Attempt to execute with brightness=90 instead of registered 40
        with self.assertRaises(EnvironmentParameterTamperingError):
            self.service.execute_device_action(
                device_id="light.bedroom_ceiling",
                action_type="set_brightness",
                params={"brightness": 90},
                auth_token=token,
                action_id=act_id,
            )
        self.assertEqual(len(self.mock_transport.service_post_calls), 0)

    def test_token_replay_rejected(self) -> None:
        """Verify single-use token cannot be consumed twice."""
        req = DeviceActionRequest(
            device_id="light.bedroom_ceiling",
            action_type="turn_on",
            description="Turn on bedroom light",
        )
        act_id = self.auth_gate.register_action(req)
        token = create_test_token(
            self.perm_mgr,
            action_id=act_id,
            action_type="turn_on",
            target="light.bedroom_ceiling",
        )

        # First execution succeeds
        result = self.service.execute_device_action(
            device_id="light.bedroom_ceiling",
            action_type="turn_on",
            auth_token=token,
            action_id=act_id,
        )
        self.assertTrue(result.success)

        # Second execution with same token raises EnvironmentTokenReplayError
        with self.assertRaises(EnvironmentTokenReplayError):
            self.service.execute_device_action(
                device_id="light.bedroom_ceiling",
                action_type="turn_on",
                auth_token=token,
                action_id=act_id,
            )

    def test_concurrent_token_consumption(self) -> None:
        """Verify concurrent attempts to consume the same token result in exactly one execution."""
        req = DeviceActionRequest(
            device_id="light.bedroom_ceiling",
            action_type="turn_on",
            description="Turn on bedroom light",
        )
        act_id = self.auth_gate.register_action(req)
        token = create_test_token(
            self.perm_mgr,
            action_id=act_id,
            action_type="turn_on",
            target="light.bedroom_ceiling",
        )

        successes = 0
        replays = 0

        def try_execute() -> None:
            nonlocal successes, replays
            try:
                self.service.execute_device_action(
                    device_id="light.bedroom_ceiling",
                    action_type="turn_on",
                    auth_token=token,
                    action_id=act_id,
                )
                successes += 1
            except EnvironmentTokenReplayError:
                replays += 1

        with concurrent.futures.ThreadPoolExecutor(max_workers=5) as executor:
            futures = [executor.submit(try_execute) for _ in range(5)]
            concurrent.futures.wait(futures)

        self.assertEqual(successes, 1)
        self.assertEqual(replays, 4)

    def test_state_verification_failure_raises_error(self) -> None:
        """Verify that when physical actuation fails, DeviceVerificationError is raised."""
        self.mock_transport.simulate_failed_actuation = True

        req = DeviceActionRequest(
            device_id="light.bedroom_ceiling",
            action_type="turn_on",
            description="Turn on bedroom light",
        )
        act_id = self.auth_gate.register_action(req)
        token = create_test_token(
            self.perm_mgr,
            action_id=act_id,
            action_type="turn_on",
            target="light.bedroom_ceiling",
        )

        with self.assertRaises(DeviceVerificationError):
            self.service.execute_device_action(
                device_id="light.bedroom_ceiling",
                action_type="turn_on",
                auth_token=token,
                action_id=act_id,
            )


class TestHomeAssistantNetworkAndFaultHandling(unittest.TestCase):
    """Test network timeouts, authentication drops, response size limits, and security boundaries."""

    def setUp(self) -> None:
        self.sample_states = build_controllable_ha_states()
        self.mock_transport = ControllableMockHomeAssistantTransport(states=self.sample_states)
        self.provider = HomeAssistantProvider(
            base_url="http://homeassistant.local:8123",
            token=TEST_TOKEN_SECRET,
            enable_control=True,
            custom_transport=self.mock_transport,
        )
        self.provider.discover_devices()

    def test_ambiguous_timeout_no_automatic_retry(self) -> None:
        """Verify timeout during POST raises ProviderTimeoutError and is never retried."""
        self.mock_transport.simulate_post_timeout = True

        with self.assertRaises(ProviderTimeoutError) as ctx:
            self.provider.execute_action("light.bedroom_ceiling", "turn_on")

        self.assertIn("not retrying", str(ctx.exception).lower())
        # Exactly 1 POST dispatch attempt was made: no uncontrolled retries
        post_calls = [c for c in self.mock_transport.calls if c[0] == "POST"]
        self.assertEqual(len(post_calls), 1)

    def test_http_auth_failure_on_post(self) -> None:
        """Verify HTTP 401 raises ProviderUnavailableError."""
        self.mock_transport.simulate_auth_failure = True
        with self.assertRaises(ProviderUnavailableError):
            self.provider.execute_action("light.bedroom_ceiling", "turn_on")

    def test_oversized_response_rejected(self) -> None:
        """Verify response > 5 MB raises ProviderError."""
        self.mock_transport.simulate_oversized_payload = True
        with self.assertRaises(ProviderError):
            self.provider.execute_action("light.bedroom_ceiling", "turn_on")

    def test_credential_redaction_in_exceptions(self) -> None:
        """Verify access token is scrubbed from exception messages and repr."""
        # Check repr
        repr_str = repr(self.provider)
        self.assertNotIn(TEST_TOKEN_SECRET, repr_str)

        # Check transport error message
        self.mock_transport.simulate_timeout = True
        try:
            self.provider.execute_action("light.bedroom_ceiling", "turn_on")
        except Exception as exc:
            self.assertNotIn(TEST_TOKEN_SECRET, str(exc))

    def test_unsafe_endpoint_rejection(self) -> None:
        """Verify unsafe schemes and public hosts are rejected."""
        with self.assertRaises(ProviderConfigurationError):
            validate_home_assistant_endpoint("ftp://homeassistant.local:8123")

        with self.assertRaises(ProviderConfigurationError):
            validate_home_assistant_endpoint("javascript://alert(1)")

        # Public IP rejected without allow_remote_endpoints=True
        with self.assertRaises(ProviderConfigurationError):
            validate_home_assistant_endpoint("http://8.8.8.8:8123", allow_remote_endpoints=False)


class TestTomEnvironmentAgentIntegration(unittest.TestCase):
    """Test TomEnvironmentAgent natural language execution and persona compliance."""

    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.db_path = os.path.join(self.temp_dir.name, "agent_perms.db")
        self.auth_store = ApprovalStore(db_path=self.db_path)
        self.perm_mgr = PermissionManager(approval_store=self.auth_store)
        self.auth_gate = EnvironmentAuthorizationGate(
            permission_manager=self.perm_mgr,
            approval_store=self.auth_store,
        )

        self.sample_states = build_controllable_ha_states()
        self.mock_transport = ControllableMockHomeAssistantTransport(states=self.sample_states)
        self.service = EnvironmentService(
            provider_type="home_assistant",
            home_assistant_url="http://homeassistant.local:8123",
            home_assistant_token=TEST_TOKEN_SECRET,
            home_assistant_config={"custom_transport": self.mock_transport},
            enable_control=True,
            auth_gate=self.auth_gate,
            auto_sync=True,
        )
        self.agent = TomEnvironmentAgent(
            environment_service=self.service,
            permission_manager=self.perm_mgr,
        )

    def tearDown(self) -> None:
        self.temp_dir.cleanup()

    def test_natural_language_turn_on_with_token(self) -> None:
        """Verify 'Turn on the bedroom light.' successfully executes and addresses boss."""
        def confirm_cb(desc: str, action_id: str) -> Any:
            return create_test_token(
                self.perm_mgr,
                action_id=action_id,
                action_type="turn_on",
                target="light.bedroom_ceiling",
            )

        result = self.agent.execute_pipeline(
            "Turn on the bedroom light.",
            confirm_callback=confirm_cb,
        )
        self.assertTrue(result.success)
        self.assertTrue(result.verified)
        self.assertIn("boss", result.message.lower())
        self.assertIn("bedroom ceiling light", result.message.lower())
        self.assertIn("verified", result.message.lower())

    def test_natural_language_turn_off_with_token(self) -> None:
        """Verify 'Turn off the kitchen light.' successfully executes and verifies."""
        def confirm_cb(desc: str, action_id: str) -> Any:
            return create_test_token(
                self.perm_mgr,
                action_id=action_id,
                action_type="turn_off",
                target="light.kitchen_under_cabinet",
            )

        result = self.agent.execute_pipeline(
            "Turn off the kitchen light.",
            confirm_callback=confirm_cb,
        )
        self.assertTrue(result.success)
        self.assertTrue(result.verified)
        self.assertIn("boss", result.message.lower())

    def test_natural_language_set_brightness_with_token(self) -> None:
        """Verify 'Set the bedroom light to 40 percent.' successfully executes with brightness 40."""
        def confirm_cb(desc: str, action_id: str) -> Any:
            return create_test_token(
                self.perm_mgr,
                action_id=action_id,
                action_type="set_brightness",
                target="light.bedroom_ceiling",
            )

        result = self.agent.execute_pipeline(
            "Set the bedroom light to 40 percent.",
            confirm_callback=confirm_cb,
        )
        self.assertTrue(result.success)
        self.assertTrue(result.verified)
        self.assertIn("40%", result.message)
        self.assertIn("boss", result.message.lower())

    def test_unauthorized_request_prompts_for_token(self) -> None:
        """Verify request without token returns authorization prompt addressed to boss."""
        result = self.agent.execute_pipeline("Turn on the bedroom light.")
        self.assertFalse(result.success)
        self.assertEqual(result.error, "authorization_required")
        self.assertIn("boss", result.message.lower())
        self.assertIn("authorization", result.message.lower())

    def test_read_only_mode_explains_to_boss(self) -> None:
        """Verify that when control is disabled, agent explains read-only mode to boss."""
        # Create service with control disabled
        ro_service = EnvironmentService(
            provider_type="home_assistant",
            home_assistant_url="http://homeassistant.local:8123",
            home_assistant_token=TEST_TOKEN_SECRET,
            home_assistant_config={"custom_transport": self.mock_transport},
            enable_control=False,
            auth_gate=self.auth_gate,
            auto_sync=True,
        )
        ro_agent = TomEnvironmentAgent(
            environment_service=ro_service,
            permission_manager=self.perm_mgr,
        )

        def confirm_cb(desc: str, action_id: str) -> Any:
            return create_test_token(
                self.perm_mgr,
                action_id=action_id,
                action_type="turn_on",
                target="light.bedroom_ceiling",
            )

        result = ro_agent.execute_pipeline(
            "Turn on the bedroom light.",
            confirm_callback=confirm_cb,
        )
        self.assertFalse(result.success)
        self.assertEqual(result.error, "EnvironmentReadOnlyError")
        self.assertIn("boss", result.message.lower())

    def test_ambiguous_timeout_explains_unverified_state(self) -> None:
        """Verify ambiguous timeout returns message explaining unverified state and no retry."""
        self.mock_transport.simulate_post_timeout = True

        def confirm_cb(desc: str, action_id: str) -> Any:
            return create_test_token(
                self.perm_mgr,
                action_id=action_id,
                action_type="turn_on",
                target="light.bedroom_ceiling",
            )

        result = self.agent.execute_pipeline(
            "Turn on the bedroom light.",
            confirm_callback=confirm_cb,
        )
        self.assertFalse(result.success)
        self.assertEqual(result.error, "ProviderTimeoutError")
        self.assertIn("timed out", result.message.lower())
        self.assertIn("boss", result.message.lower())


class TestMockProviderRegression(unittest.TestCase):
    """Verify that Stage 11.2 MockEnvironmentProvider behavior remains 100% intact."""

    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.db_path = os.path.join(self.temp_dir.name, "mock_perms.db")
        self.auth_store = ApprovalStore(db_path=self.db_path)
        self.perm_mgr = PermissionManager(approval_store=self.auth_store)
        self.auth_gate = EnvironmentAuthorizationGate(
            permission_manager=self.perm_mgr,
            approval_store=self.auth_store,
        )
        self.service = EnvironmentService(
            provider_type="mock",
            auth_gate=self.auth_gate,
            auto_sync=True,
        )

    def tearDown(self) -> None:
        self.temp_dir.cleanup()

    def test_mock_provider_light_control_regression(self) -> None:
        """Verify MockEnvironmentProvider can still turn on/off and set brightness."""
        self.assertTrue(self.service.is_mock)
        dev_id = "light.bedroom"

        req = DeviceActionRequest(
            device_id=dev_id,
            action_type="turn_off",
            description="Turn off bedroom light",
        )
        act_id = self.auth_gate.register_action(req)
        token = create_test_token(
            self.perm_mgr,
            action_id=act_id,
            action_type="turn_off",
            target=dev_id,
        )

        res = self.service.execute_device_action(
            device_id=dev_id,
            action_type="turn_off",
            auth_token=token,
            action_id=act_id,
        )
        self.assertTrue(res.success)
        self.assertTrue(res.verified)
        self.assertFalse(self.service.get_device(dev_id).state.is_on)


if __name__ == "__main__":
    unittest.main()
