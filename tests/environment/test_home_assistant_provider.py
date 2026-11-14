"""Unit, security, and integration tests for HomeAssistantProvider in Stage 11.3."""

from __future__ import annotations

import json
import os
import shutil
import tempfile
import unittest
from typing import Any, Dict, List, Optional, Tuple

from openjarvis.automation.permissions import PermissionManager
from openjarvis.environment.models import (
    DeviceAvailability,
    DeviceCapability,
    DeviceCategory,
    DeviceNotFoundError,
    DeviceState,
    EnvironmentReadOnlyError,
    InvalidDeviceDataError,
    ProviderConfigurationError,
    ProviderError,
    ProviderTimeoutError,
    ProviderUnavailableError,
    RoomInfo,
)
from openjarvis.environment.permissions import EnvironmentAuthorizationGate
from openjarvis.environment.providers.home_assistant import (
    HomeAssistantProvider,
    is_local_or_private_host,
    validate_home_assistant_endpoint,
)
from openjarvis.environment.registry import DeviceRegistry
from openjarvis.environment.service import EnvironmentService
from openjarvis.tools.approval_store import ApprovalStore
from tests.test_token_helper import create_test_token

TEST_TOKEN_SECRET = "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.test_super_secret_token_12345"


class MockHomeAssistantTransport:
    """Deterministic in-memory mock transport simulating Home Assistant REST API."""

    def __init__(self, states: Optional[List[Dict[str, Any]]] = None, areas: Optional[List[Dict[str, Any]]] = None) -> None:
        self.states: Dict[str, Dict[str, Any]] = {}
        if states:
            for s in states:
                self.states[s["entity_id"]] = s
        self.areas = areas or [
            {"area_id": "bedroom", "name": "Master Bedroom"},
            {"area_id": "kitchen", "name": "Kitchen"},
            {"area_id": "living_room", "name": "Living Room"},
        ]
        self.simulate_auth_failure = False
        self.simulate_timeout = False
        self.simulate_connection_refused = False
        self.simulate_invalid_json = False
        self.simulate_oversized_payload = False
        self.calls: List[Tuple[str, str, Dict[str, str]]] = []

    def __call__(self, method: str, url: str, headers: Dict[str, str]) -> Tuple[int, bytes]:
        self.calls.append((method, url, headers))

        if self.simulate_timeout:
            raise TimeoutError("Simulated socket connection timeout.")

        if self.simulate_connection_refused:
            raise ConnectionRefusedError("Simulated connection refused.")

        auth_header = headers.get("Authorization", "")
        if self.simulate_auth_failure or not auth_header.startswith("Bearer "):
            return (401, b'{"message": "Unauthorized"}')

        # Check API health
        if url.endswith("/api/"):
            return (200, json.dumps({"message": "API running."}).encode("utf-8"))

        # Area registry
        if url.endswith("/api/config/area_registry/list"):
            return (200, json.dumps(self.areas).encode("utf-8"))

        # Discovery / all states
        if url.endswith("/api/states"):
            if self.simulate_oversized_payload:
                return (200, b"X" * (6 * 1024 * 1024))  # 6 MB
            if self.simulate_invalid_json:
                return (200, b"{invalid_json: not valid!")
            all_states = list(self.states.values())
            return (200, json.dumps(all_states).encode("utf-8"))

        # Single entity state
        if "/api/states/" in url:
            entity_id = url.split("/api/states/")[-1]
            if entity_id in self.states:
                return (200, json.dumps(self.states[entity_id]).encode("utf-8"))
            return (404, json.dumps({"message": f"Entity not found: {entity_id}"}).encode("utf-8"))

        return (404, b'{"message": "Not Found"}')


def build_sample_ha_states() -> List[Dict[str, Any]]:
    """Build a rich set of realistic Home Assistant entity states."""
    return [
        # 1. Lights
        {
            "entity_id": "light.bedroom_ceiling",
            "state": "on",
            "attributes": {
                "friendly_name": "Bedroom Ceiling Light",
                "brightness": 204,  # ~80%
                "area_id": "bedroom",
                "supported_color_modes": ["brightness"],
            },
        },
        {
            "entity_id": "light.kitchen_under_cabinet",
            "state": "off",
            "attributes": {
                "friendly_name": "Kitchen Counter Light",
                "area_id": "kitchen",
            },
        },
        # 2. Temperature Sensors (Celsius, Fahrenheit, Kelvin)
        {
            "entity_id": "sensor.living_room_temperature",
            "state": "22.5",
            "attributes": {
                "device_class": "temperature",
                "unit_of_measurement": "°C",
                "friendly_name": "Living Room Temp",
                "area_id": "living_room",
            },
        },
        {
            "entity_id": "sensor.patio_temperature",
            "state": "68.0",  # 68°F = 20.0°C
            "attributes": {
                "device_class": "temperature",
                "unit_of_measurement": "°F",
                "friendly_name": "Patio Temperature",
            },
        },
        {
            "entity_id": "sensor.freezer_temperature",
            "state": "255.15",  # 255.15 K = -18.0°C
            "attributes": {
                "device_class": "temperature",
                "unit_of_measurement": "K",
                "friendly_name": "Freezer Temp",
            },
        },
        # 3. Humidity Sensor
        {
            "entity_id": "sensor.bathroom_humidity",
            "state": "65.4",
            "attributes": {
                "device_class": "humidity",
                "unit_of_measurement": "%",
                "friendly_name": "Bathroom Humidity",
            },
        },
        # 4. Motion Sensor
        {
            "entity_id": "binary_sensor.hallway_motion",
            "state": "on",
            "attributes": {
                "device_class": "motion",
                "friendly_name": "Hallway Motion Sensor",
            },
        },
        # 5. Door / Window Contact Sensor
        {
            "entity_id": "binary_sensor.front_door",
            "state": "off",  # off = closed
            "attributes": {
                "device_class": "door",
                "friendly_name": "Front Door Contact",
            },
        },
        {
            "entity_id": "binary_sensor.balcony_window",
            "state": "on",  # on = open
            "attributes": {
                "device_class": "window",
                "friendly_name": "Balcony Window Contact",
            },
        },
        # 6. Unavailable / Offline devices
        {
            "entity_id": "sensor.attic_temp",
            "state": "unavailable",
            "attributes": {
                "device_class": "temperature",
                "unit_of_measurement": "°C",
                "friendly_name": "Attic Sensor",
            },
        },
        {
            "entity_id": "binary_sensor.garage_motion",
            "state": "unknown",
            "attributes": {
                "device_class": "motion",
                "friendly_name": "Garage Motion",
            },
        },
        # 7. Unsupported Domains (should be skipped during discovery)
        {
            "entity_id": "automation.night_routine",
            "state": "on",
            "attributes": {"friendly_name": "Night Routine"},
        },
        {
            "entity_id": "camera.front_porch",
            "state": "idle",
            "attributes": {"friendly_name": "Front Porch Camera"},
        },
        {
            "entity_id": "script.backup_data",
            "state": "off",
            "attributes": {"friendly_name": "Backup Script"},
        },
        {
            "entity_id": "sun.sun",
            "state": "above_horizon",
            "attributes": {"friendly_name": "Sun"},
        },
    ]


class TestHomeAssistantSecurityAndEndpoints(unittest.TestCase):
    """Test endpoint safety validation, credential protection, and token redaction."""

    def test_local_endpoint_validation_success(self) -> None:
        """Verify valid local/private Home Assistant endpoints are accepted."""
        valid_urls = [
            "http://homeassistant.local:8123",
            "http://homeassistant.local:8123/",
            "http://192.168.1.100:8123",
            "http://10.0.0.15:8123",
            "http://172.16.0.5:8123",
            "http://127.0.0.1:8123",
            "http://localhost:8123",
            "http://myhome.lan:8123",
            "http://myhass.home:8123",
            "http://hass.internal:8123",
            "https://192.168.1.50:8123",
        ]
        for url in valid_urls:
            cleaned = validate_home_assistant_endpoint(url, allow_remote_endpoints=False)
            self.assertFalse(cleaned.endswith("/"))
            self.assertTrue(cleaned.startswith("http"))

    def test_unsafe_schemes_rejected(self) -> None:
        """Verify non-HTTP schemes are strictly rejected with ProviderConfigurationError."""
        unsafe_schemes = [
            "ftp://homeassistant.local:8123",
            "file:///etc/passwd",
            "javascript:alert(1)",
            "data:text/html,<html>",
            "ws://homeassistant.local:8123",
            "gopher://homeassistant.local:8123",
        ]
        for u in unsafe_schemes:
            with self.assertRaises(ProviderConfigurationError):
                validate_home_assistant_endpoint(u)

    def test_remote_public_endpoints_rejected_by_default(self) -> None:
        """Verify public or external endpoints are rejected by default unless allow_remote_endpoints=True."""
        remote_urls = [
            "http://example.com:8123",
            "https://myha.duckdns.org:8123",
            "https://myhome.ui.nabu.casa",
            "http://8.8.8.8:8123",
        ]
        for u in remote_urls:
            with self.assertRaises(ProviderConfigurationError):
                validate_home_assistant_endpoint(u, allow_remote_endpoints=False)

        # When allow_remote_endpoints=True, public endpoints succeed
        cleaned = validate_home_assistant_endpoint("https://myha.duckdns.org:8123", allow_remote_endpoints=True)
        self.assertEqual(cleaned, "https://myha.duckdns.org:8123")

    def test_missing_or_empty_url_rejected(self) -> None:
        """Verify empty or missing URLs raise ProviderConfigurationError."""
        with self.assertRaises(ProviderConfigurationError):
            validate_home_assistant_endpoint("")
        with self.assertRaises(ProviderConfigurationError):
            validate_home_assistant_endpoint("   ")

    def test_missing_token_raises_configuration_error(self) -> None:
        """Verify initializing provider without token raises ProviderConfigurationError."""
        # Ensure environment has no token
        old_hass_token = os.environ.pop("HASS_TOKEN", None)
        old_ha_token = os.environ.pop("HOMEASSISTANT_TOKEN", None)
        try:
            with self.assertRaises(ProviderConfigurationError):
                HomeAssistantProvider(base_url="http://homeassistant.local:8123", token=None)
            with self.assertRaises(ProviderConfigurationError):
                HomeAssistantProvider(base_url="http://homeassistant.local:8123", token="   ")
        finally:
            if old_hass_token:
                os.environ["HASS_TOKEN"] = old_hass_token
            if old_ha_token:
                os.environ["HOMEASSISTANT_TOKEN"] = old_ha_token

    def test_token_redacted_in_repr_and_str(self) -> None:
        """Verify access token is never leaked in repr or str output."""
        prov = HomeAssistantProvider(
            base_url="http://homeassistant.local:8123",
            token=TEST_TOKEN_SECRET,
            custom_transport=MockHomeAssistantTransport(),
        )
        self.assertNotIn(TEST_TOKEN_SECRET, repr(prov))
        self.assertNotIn(TEST_TOKEN_SECRET, str(prov))
        self.assertIn("homeassistant.local", repr(prov))

    def test_token_redacted_in_exception_messages(self) -> None:
        """Verify error messages scrub the token completely."""
        prov = HomeAssistantProvider(
            base_url="http://homeassistant.local:8123",
            token=TEST_TOKEN_SECRET,
            custom_transport=MockHomeAssistantTransport(),
        )
        redacted = prov._redact_token(f"Failed to connect using token {TEST_TOKEN_SECRET} at endpoint")
        self.assertNotIn(TEST_TOKEN_SECRET, redacted)
        self.assertIn("***REDACTED***", redacted)


class TestHomeAssistantDeviceMappingAndDiscovery(unittest.TestCase):
    """Test device mapping, sensor conversions, availability, and discovery."""

    def setUp(self) -> None:
        self.sample_states = build_sample_ha_states()
        self.mock_transport = MockHomeAssistantTransport(states=self.sample_states)
        self.provider = HomeAssistantProvider(
            base_url="http://homeassistant.local:8123",
            token=TEST_TOKEN_SECRET,
            custom_transport=self.mock_transport,
        )

    def test_provider_metadata_and_mock_flag(self) -> None:
        """Verify provider identity, non-mock status (is_mock=False), and health check."""
        self.assertEqual(self.provider.provider_id, "home_assistant")
        self.assertEqual(self.provider.provider_name, "Home Assistant")
        self.assertFalse(self.provider.is_mock)  # Must be False for real integration
        self.assertTrue(self.provider.health_check())
        self.assertTrue(self.provider.is_available)

    def test_device_discovery_maps_supported_categories(self) -> None:
        """Verify discover_devices returns typed Devices and skips unsupported domains."""
        devices = self.provider.discover_devices()
        self.assertGreaterEqual(len(devices), 8)

        categories = {d.category for d in devices}
        self.assertIn(DeviceCategory.LIGHT, categories)
        self.assertIn(DeviceCategory.TEMPERATURE_SENSOR, categories)
        self.assertIn(DeviceCategory.HUMIDITY_SENSOR, categories)
        self.assertIn(DeviceCategory.MOTION_SENSOR, categories)
        self.assertIn(DeviceCategory.CONTACT_SENSOR, categories)

        # Confirm unsupported domains (automation, camera, script, sun) were skipped
        entity_ids = {d.device_id for d in devices}
        self.assertNotIn("automation.night_routine", entity_ids)
        self.assertNotIn("camera.front_porch", entity_ids)
        self.assertNotIn("script.backup_data", entity_ids)
        self.assertNotIn("sun.sun", entity_ids)

    def test_light_mapping_and_brightness_conversion(self) -> None:
        """Verify light mapping converts 0-255 scale to 0-100% brightness and maps power state."""
        # 1. On light with brightness 204 (80%)
        light_on = self.provider.get_device_status("light.bedroom_ceiling")
        self.assertEqual(light_on.category, DeviceCategory.LIGHT)
        self.assertEqual(light_on.availability, DeviceAvailability.ONLINE)
        self.assertTrue(light_on.state.is_on)
        self.assertEqual(light_on.state.brightness, 80)
        self.assertIn(DeviceCapability.SET_POWER, light_on.capabilities)
        self.assertIn(DeviceCapability.SET_BRIGHTNESS, light_on.capabilities)
        self.assertIsNotNone(light_on.room)
        assert light_on.room is not None
        self.assertEqual(light_on.room.name, "Master Bedroom")

        # 2. Off light with 0 brightness
        light_off = self.provider.get_device_status("light.kitchen_under_cabinet")
        self.assertFalse(light_off.state.is_on)
        self.assertEqual(light_off.state.brightness, 0)

    def test_temperature_unit_conversions(self) -> None:
        """Verify temperature conversions for Celsius, Fahrenheit, and Kelvin."""
        # 1. Celsius: 22.5°C
        temp_c = self.provider.get_device_status("sensor.living_room_temperature")
        self.assertEqual(temp_c.state.current_temperature, 22.5)

        # 2. Fahrenheit: 68.0°F -> 20.0°C
        temp_f = self.provider.get_device_status("sensor.patio_temperature")
        self.assertEqual(temp_f.state.current_temperature, 20.0)

        # 3. Kelvin: 255.15 K -> -18.0°C
        temp_k = self.provider.get_device_status("sensor.freezer_temperature")
        self.assertEqual(temp_k.state.current_temperature, -18.0)

    def test_humidity_sensor_mapping(self) -> None:
        """Verify humidity sensor maps humidity value and category."""
        humidity = self.provider.get_device_status("sensor.bathroom_humidity")
        self.assertEqual(humidity.category, DeviceCategory.HUMIDITY_SENSOR)
        self.assertEqual(humidity.state.humidity, 65.4)

    def test_motion_and_contact_binary_sensors(self) -> None:
        """Verify binary sensor mapping for motion and contact (on=open, off=closed)."""
        # Motion detected
        motion = self.provider.get_device_status("binary_sensor.hallway_motion")
        self.assertEqual(motion.category, DeviceCategory.MOTION_SENSOR)
        self.assertTrue(motion.state.motion_detected)

        # Front door closed (off)
        door_closed = self.provider.get_device_status("binary_sensor.front_door")
        self.assertEqual(door_closed.category, DeviceCategory.CONTACT_SENSOR)
        self.assertFalse(door_closed.state.contact_open)

        # Balcony window open (on)
        window_open = self.provider.get_device_status("binary_sensor.balcony_window")
        self.assertEqual(window_open.category, DeviceCategory.CONTACT_SENSOR)
        self.assertTrue(window_open.state.contact_open)

    def test_unavailable_and_unknown_states_honored(self) -> None:
        """Verify unavailable and unknown states are not misrepresented as online."""
        # Unavailable
        attic = self.provider.get_device_status("sensor.attic_temp")
        self.assertEqual(attic.availability, DeviceAvailability.UNAVAILABLE)
        self.assertIsNone(attic.state.current_temperature)

        # Unknown
        garage = self.provider.get_device_status("binary_sensor.garage_motion")
        self.assertEqual(garage.availability, DeviceAvailability.OFFLINE)
        self.assertFalse(garage.state.motion_detected)

    def test_get_sensor_reading_success_and_offline_failure(self) -> None:
        """Verify get_sensor_reading retrieves readings and rejects offline sensors."""
        reading = self.provider.get_sensor_reading("sensor.living_room_temperature", "temperature")
        self.assertEqual(reading.sensor_type, "temperature")
        self.assertEqual(reading.value, 22.5)
        self.assertEqual(reading.unit, "°C")

        # Offline / unavailable sensor raises ProviderUnavailableError
        with self.assertRaises(ProviderUnavailableError):
            self.provider.get_sensor_reading("sensor.attic_temp", "temperature")

    def test_unsupported_entity_raises_device_not_found(self) -> None:
        """Verify requesting status of non-existent or unsupported domain entity raises DeviceNotFoundError."""
        with self.assertRaises(DeviceNotFoundError):
            self.provider.get_device_status("sensor.non_existent")

        # Unsupported domain (camera)
        with self.assertRaises(DeviceNotFoundError):
            self.provider.get_device_status("camera.front_porch")

    def test_action_execution_fails_closed_read_only(self) -> None:
        """Verify execute_action strictly raises EnvironmentReadOnlyError (hardware control disabled)."""
        with self.assertRaises(EnvironmentReadOnlyError):
            self.provider.execute_action("light.bedroom_ceiling", "turn_on")

        with self.assertRaises(EnvironmentReadOnlyError):
            self.provider.execute_action(
                "light.bedroom_ceiling", "set_brightness", {"brightness": 50}
            )


class TestHomeAssistantFailureModesAndBoundaries(unittest.TestCase):
    """Test HTTP errors, timeouts, oversized payloads, and authentication failures."""

    def test_authentication_failure_raises_provider_unavailable(self) -> None:
        """Verify HTTP 401 raises ProviderUnavailableError."""
        transport = MockHomeAssistantTransport()
        transport.simulate_auth_failure = True
        prov = HomeAssistantProvider(
            base_url="http://homeassistant.local:8123",
            token=TEST_TOKEN_SECRET,
            custom_transport=transport,
        )
        self.assertFalse(prov.health_check())
        with self.assertRaises(ProviderUnavailableError):
            prov.discover_devices()

    def test_timeout_raises_provider_timeout_error(self) -> None:
        """Verify connection or read timeout raises ProviderTimeoutError."""
        transport = MockHomeAssistantTransport()
        transport.simulate_timeout = True
        prov = HomeAssistantProvider(
            base_url="http://homeassistant.local:8123",
            token=TEST_TOKEN_SECRET,
            custom_transport=transport,
        )
        with self.assertRaises(ProviderTimeoutError):
            prov.discover_devices()

    def test_connection_refused_raises_provider_unavailable_error(self) -> None:
        """Verify connection refused raises ProviderUnavailableError."""
        transport = MockHomeAssistantTransport()
        transport.simulate_connection_refused = True
        prov = HomeAssistantProvider(
            base_url="http://homeassistant.local:8123",
            token=TEST_TOKEN_SECRET,
            custom_transport=transport,
        )
        with self.assertRaises(ProviderUnavailableError):
            prov.discover_devices()

    def test_invalid_json_raises_invalid_device_data_error(self) -> None:
        """Verify malformed JSON raises InvalidDeviceDataError."""
        transport = MockHomeAssistantTransport()
        transport.simulate_invalid_json = True
        prov = HomeAssistantProvider(
            base_url="http://homeassistant.local:8123",
            token=TEST_TOKEN_SECRET,
            custom_transport=transport,
        )
        with self.assertRaises(InvalidDeviceDataError):
            prov.discover_devices()

    def test_oversized_payload_raises_provider_error(self) -> None:
        """Verify response payload exceeding max_response_bytes raises ProviderError."""
        transport = MockHomeAssistantTransport()
        transport.simulate_oversized_payload = True
        prov = HomeAssistantProvider(
            base_url="http://homeassistant.local:8123",
            token=TEST_TOKEN_SECRET,
            max_response_bytes=1024 * 1024,  # 1 MB
            custom_transport=transport,
        )
        with self.assertRaises(ProviderError):
            prov.discover_devices()


class TestEnvironmentServiceProviderSelection(unittest.TestCase):
    """Test safe provider selection ('mock' vs 'home_assistant') in EnvironmentService."""

    def setUp(self) -> None:
        self.temp_dir = tempfile.mkdtemp(prefix="tom_service_sel_test_")
        self.db_path = os.path.join(self.temp_dir, "approvals.db")
        self.approval_store = ApprovalStore(db_path=self.db_path)
        self.perm_mgr = PermissionManager(approval_store=self.approval_store)
        self.auth_gate = EnvironmentAuthorizationGate(
            permission_manager=self.perm_mgr,
            approval_store=self.approval_store,
        )

    def tearDown(self) -> None:
        self.approval_store.close()
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_default_selection_is_mock(self) -> None:
        """Verify default provider is MockEnvironmentProvider when unspecified."""
        service = EnvironmentService(auth_gate=self.auth_gate, auto_sync=False)
        self.assertTrue(service.is_mock)
        self.assertEqual(service.primary_provider.provider_id, "mock_provider")

    def test_explicit_mock_provider_selection(self) -> None:
        """Verify provider_type='mock' explicitly loads MockEnvironmentProvider."""
        service = EnvironmentService(
            provider_type="mock",
            auth_gate=self.auth_gate,
            auto_sync=False,
        )
        self.assertTrue(service.is_mock)
        self.assertEqual(service.primary_provider.provider_id, "mock_provider")

    def test_explicit_home_assistant_selection_success(self) -> None:
        """Verify provider_type='home_assistant' loads HomeAssistantProvider with is_mock=False."""
        sample_states = build_sample_ha_states()
        mock_transport = MockHomeAssistantTransport(states=sample_states)

        service = EnvironmentService(
            provider_type="home_assistant",
            home_assistant_url="http://homeassistant.local:8123",
            home_assistant_token=TEST_TOKEN_SECRET,
            home_assistant_config={"custom_transport": mock_transport},
            auth_gate=self.auth_gate,
            auto_sync=True,
        )
        self.assertFalse(service.is_mock)
        self.assertEqual(service.primary_provider.provider_id, "home_assistant")

        # Verify devices were synchronized into registry
        dev = service.get_device("light.bedroom_ceiling")
        self.assertEqual(dev.name, "Bedroom Ceiling Light")
        self.assertEqual(dev.state.brightness, 80)

    def test_home_assistant_missing_configuration_fails_without_fallback(self) -> None:
        """Verify missing Home Assistant config raises ProviderConfigurationError without falling back to mock."""
        old_hass_url = os.environ.pop("HASS_URL", None)
        old_hass_token = os.environ.pop("HASS_TOKEN", None)
        try:
            with self.assertRaises(ProviderConfigurationError):
                EnvironmentService(
                    provider_type="home_assistant",
                    home_assistant_url=None,
                    home_assistant_token=None,
                    auth_gate=self.auth_gate,
                    auto_sync=False,
                )
        finally:
            if old_hass_url:
                os.environ["HASS_URL"] = old_hass_url
            if old_hass_token:
                os.environ["HASS_TOKEN"] = old_hass_token

    def test_unsupported_provider_type_raises_error(self) -> None:
        """Verify unsupported provider name raises ProviderConfigurationError."""
        with self.assertRaises(ProviderConfigurationError):
            EnvironmentService(provider_type="tuya_cloud", auto_sync=False)

    def test_real_ha_provider_action_fails_closed_through_service(self) -> None:
        """Verify attempting state-changing action on Home Assistant device fails closed."""
        sample_states = build_sample_ha_states()
        mock_transport = MockHomeAssistantTransport(states=sample_states)

        service = EnvironmentService(
            provider_type="home_assistant",
            home_assistant_url="http://homeassistant.local:8123",
            home_assistant_token=TEST_TOKEN_SECRET,
            home_assistant_config={"custom_transport": mock_transport},
            auth_gate=self.auth_gate,
            auto_sync=True,
        )

        from openjarvis.environment.models import DeviceActionRequest
        req = DeviceActionRequest(
            device_id="light.bedroom_ceiling",
            action_type="turn_on",
            description="Turn on bedroom ceiling light",
        )
        act_id = self.auth_gate.register_action(req)
        token = create_test_token(
            self.perm_mgr,
            action_id=act_id,
            action_type="turn_on",
            target="light.bedroom_ceiling",
        )

        # Service attempt to execute action on HA provider strictly raises EnvironmentReadOnlyError
        with self.assertRaises(EnvironmentReadOnlyError):
            service.execute_device_action(
                device_id="light.bedroom_ceiling",
                action_type="turn_on",
                auth_token=token,
                action_id=act_id,
            )


if __name__ == "__main__":
    unittest.main()
