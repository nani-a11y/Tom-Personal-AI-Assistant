"""Unit tests for MockEnvironmentProvider in Stage 11.2."""

from __future__ import annotations

import unittest

from openjarvis.environment.mock_provider import MockEnvironmentProvider
from openjarvis.environment.models import (
    DeviceAvailability,
    DeviceCategory,
    DeviceNotFoundError,
    DeviceOfflineError,
    InvalidDeviceDataError,
    ProviderError,
    ProviderTimeoutError,
    ProviderUnavailableError,
    UnsupportedDeviceActionError,
)


class TestMockEnvironmentProvider(unittest.TestCase):
    """Test mock provider device simulation, sensor readings, and state execution."""

    def setUp(self) -> None:
        self.provider = MockEnvironmentProvider()

    def test_mock_metadata_and_availability(self) -> None:
        """Verify provider identity, mock marking, and availability flag."""
        self.assertEqual(self.provider.provider_id, "mock_provider")
        self.assertTrue(self.provider.is_mock)
        self.assertTrue(self.provider.is_available)
        self.assertTrue(self.provider.health_check())

    def test_device_discovery(self) -> None:
        """Verify discovery returns lights, temperature, motion, and contact devices."""
        devices = self.provider.discover_devices()
        self.assertGreaterEqual(len(devices), 7)

        categories = {d.category for d in devices}
        self.assertIn(DeviceCategory.LIGHT, categories)
        self.assertIn(DeviceCategory.TEMPERATURE_SENSOR, categories)
        self.assertIn(DeviceCategory.MOTION_SENSOR, categories)
        self.assertIn(DeviceCategory.CONTACT_SENSOR, categories)

        # Confirm returned objects are deep copies
        dev = devices[0]
        dev.name = "Tampered Name"
        fresh = self.provider.get_device_status(dev.device_id)
        self.assertNotEqual(fresh.name, "Tampered Name")

    def test_get_device_status(self) -> None:
        """Retrieve status of known and unknown devices."""
        light = self.provider.get_device_status("light.bedroom")
        self.assertEqual(light.device_id, "light.bedroom")
        self.assertTrue(light.state.is_on)
        self.assertEqual(light.state.brightness, 80)

        contact = self.provider.get_device_status("binary_sensor.front_door")
        self.assertFalse(contact.state.contact_open)

        with self.assertRaises(DeviceNotFoundError):
            self.provider.get_device_status("unknown.device_id")

    def test_get_sensor_reading(self) -> None:
        """Retrieve specific sensor readings (temperature, motion, contact)."""
        temp = self.provider.get_sensor_reading("sensor.living_room_climate", "temperature")
        self.assertEqual(temp.sensor_type, "temperature")
        self.assertEqual(temp.value, 23.5)
        self.assertEqual(temp.unit, "°C")

        motion = self.provider.get_sensor_reading("binary_sensor.hallway_motion", "motion")
        self.assertEqual(motion.sensor_type, "motion")
        self.assertTrue(motion.value)

        contact = self.provider.get_sensor_reading("binary_sensor.front_door", "contact")
        self.assertEqual(contact.sensor_type, "contact")
        self.assertFalse(contact.value)

        # Unknown sensor type on device raises InvalidDeviceDataError
        with self.assertRaises(InvalidDeviceDataError):
            self.provider.get_sensor_reading("binary_sensor.front_door", "humidity")

    def test_offline_device_behavior(self) -> None:
        """Reading sensors on an offline device raises ProviderUnavailableError."""
        garage = self.provider.get_device_status("sensor.garage_temp")
        self.assertEqual(garage.availability, DeviceAvailability.OFFLINE)

        with self.assertRaises(ProviderUnavailableError):
            self.provider.get_sensor_reading("sensor.garage_temp", "temperature")

    def test_simulated_failures(self) -> None:
        """Verify simulated timeout, unavailable, and error modes."""
        # Timeout
        timeout_prov = MockEnvironmentProvider(simulate_timeout=True)
        with self.assertRaises(ProviderTimeoutError):
            timeout_prov.discover_devices()
        with self.assertRaises(ProviderTimeoutError):
            timeout_prov.get_device_status("light.bedroom")

        # Unavailable
        unavail_prov = MockEnvironmentProvider(simulate_unavailable=True)
        self.assertFalse(unavail_prov.is_available)
        self.assertFalse(unavail_prov.health_check())
        with self.assertRaises(ProviderUnavailableError):
            unavail_prov.discover_devices()

        # Protocol Error
        err_prov = MockEnvironmentProvider(simulate_error=True)
        self.assertFalse(err_prov.health_check())
        with self.assertRaises(ProviderError):
            err_prov.discover_devices()

    # -------------------------------------------------------------------------
    # Stage 11.2 State-Changing Action Execution Tests
    # -------------------------------------------------------------------------

    def test_execute_action_turn_off_and_turn_on(self) -> None:
        """Verify executing turn_off and turn_on updates and returns device state."""
        # Turn off bedroom light (initially on)
        new_state = self.provider.execute_action("light.bedroom", "turn_off")
        self.assertFalse(new_state.is_on)
        self.assertEqual(new_state.brightness, 0)

        # Verify provider returns updated state
        refreshed = self.provider.get_device_status("light.bedroom")
        self.assertFalse(refreshed.state.is_on)

        # Turn back on
        on_state = self.provider.execute_action("light.bedroom", "turn_on")
        self.assertTrue(on_state.is_on)
        self.assertEqual(on_state.brightness, 100)

        refreshed_on = self.provider.get_device_status("light.bedroom")
        self.assertTrue(refreshed_on.state.is_on)

    def test_execute_action_set_brightness(self) -> None:
        """Verify executing set_brightness updates brightness and power state."""
        new_state = self.provider.execute_action(
            "light.kitchen", "set_brightness", {"brightness": 45}
        )
        self.assertTrue(new_state.is_on)
        self.assertEqual(new_state.brightness, 45)

        # Setting brightness 0 automatically turns light off
        zero_state = self.provider.execute_action(
            "light.kitchen", "set_brightness", {"brightness": 0}
        )
        self.assertFalse(zero_state.is_on)
        self.assertEqual(zero_state.brightness, 0)

    def test_execute_action_brightness_bounds_validation(self) -> None:
        """Verify invalid brightness values raise InvalidDeviceDataError."""
        # Negative brightness
        with self.assertRaises(InvalidDeviceDataError):
            self.provider.execute_action("light.bedroom", "set_brightness", {"brightness": -1})

        # Exceeds 100
        with self.assertRaises(InvalidDeviceDataError):
            self.provider.execute_action("light.bedroom", "set_brightness", {"brightness": 101})

        # Non-integer / boolean brightness
        with self.assertRaises(InvalidDeviceDataError):
            self.provider.execute_action("light.bedroom", "set_brightness", {"brightness": True})
        with self.assertRaises(InvalidDeviceDataError):
            self.provider.execute_action("light.bedroom", "set_brightness", {"brightness": "high"})

    def test_execute_action_unsupported_category_rejected(self) -> None:
        """Verify attempting to control non-light devices raises UnsupportedDeviceActionError."""
        with self.assertRaises(UnsupportedDeviceActionError):
            self.provider.execute_action("binary_sensor.front_door", "turn_on")

        with self.assertRaises(UnsupportedDeviceActionError):
            self.provider.execute_action("sensor.living_room_climate", "set_brightness", {"brightness": 50})

    def test_execute_action_offline_device_rejected(self) -> None:
        """Verify attempting to control offline devices raises DeviceOfflineError."""
        # sensor.garage_temp is offline; if we had an offline light or device
        with self.assertRaises(DeviceOfflineError):
            self.provider.execute_action("sensor.garage_temp", "turn_on")

    def test_execute_action_unknown_device_rejected(self) -> None:
        """Verify attempting action on non-existent device ID raises DeviceNotFoundError."""
        with self.assertRaises(DeviceNotFoundError):
            self.provider.execute_action("light.phantom", "turn_on")

    def test_execute_action_unexpected_parameters_rejected(self) -> None:
        """Verify unexpected parameters on allowlisted actions raise InvalidDeviceDataError."""
        with self.assertRaises(InvalidDeviceDataError):
            self.provider.execute_action(
                "light.bedroom", "turn_on", {"brightness": 50, "color_temp": 4000}
            )


if __name__ == "__main__":
    unittest.main()
