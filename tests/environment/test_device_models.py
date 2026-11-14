"""Unit tests for typed smart environment data models and exceptions."""

from __future__ import annotations

import unittest
from datetime import datetime, timezone

from openjarvis.environment.models import (
    Device,
    DeviceAvailability,
    DeviceCapability,
    DeviceCategory,
    DeviceNotFoundError,
    DeviceState,
    DuplicateDeviceError,
    EnvironmentError,
    EnvironmentReadOnlyError,
    InvalidDeviceDataError,
    ProviderError,
    ProviderTimeoutError,
    ProviderUnavailableError,
    RoomInfo,
    RoomNotFoundError,
    SensorReading,
)


class TestDeviceModels(unittest.TestCase):
    """Test device models, serialization, bounds checking, and exceptions."""

    def test_enums(self) -> None:
        """Verify device category, capability, and availability enums."""
        self.assertEqual(DeviceCategory.LIGHT.value, "light")
        self.assertEqual(DeviceCategory.TEMPERATURE_SENSOR.value, "temperature_sensor")
        self.assertEqual(DeviceCategory.MOTION_SENSOR.value, "motion_sensor")
        self.assertEqual(DeviceCategory.CONTACT_SENSOR.value, "contact_sensor")

        self.assertEqual(DeviceCapability.READ_STATUS.value, "read_status")
        self.assertEqual(DeviceCapability.SET_POWER.value, "set_power")

        self.assertEqual(DeviceAvailability.ONLINE.value, "online")
        self.assertEqual(DeviceAvailability.OFFLINE.value, "offline")

    def test_sensor_reading_validation_and_serialization(self) -> None:
        """Verify SensorReading serialization, UTC timestamps, and confidence bounds."""
        now = datetime.now(timezone.utc)
        reading = SensorReading(
            sensor_type="temperature",
            value=22.5,
            unit="°C",
            timestamp=now,
            confidence=0.95,
        )
        self.assertEqual(reading.sensor_type, "temperature")
        self.assertEqual(reading.value, 22.5)
        self.assertEqual(reading.unit, "°C")
        self.assertIsNotNone(reading.timestamp.tzinfo)

        # Dictionary serialization & deserialization
        data = reading.to_dict()
        self.assertEqual(data["sensor_type"], "temperature")
        self.assertEqual(data["value"], 22.5)
        self.assertEqual(data["unit"], "°C")

        reconstructed = SensorReading.from_dict(data)
        self.assertEqual(reconstructed.sensor_type, reading.sensor_type)
        self.assertEqual(reconstructed.value, reading.value)
        self.assertEqual(reconstructed.unit, reading.unit)
        self.assertEqual(reconstructed.confidence, reading.confidence)

        # Rejection of invalid confidence
        with self.assertRaises(InvalidDeviceDataError):
            SensorReading(sensor_type="temp", value=20.0, confidence=1.5)

        with self.assertRaises(InvalidDeviceDataError):
            SensorReading(sensor_type="temp", value=20.0, confidence=-0.1)

        # Rejection of empty sensor_type
        with self.assertRaises(InvalidDeviceDataError):
            SensorReading(sensor_type="", value=20.0)

    def test_device_state_bounds_and_serialization(self) -> None:
        """Verify DeviceState brightness, temperature bounds, and serialization."""
        state = DeviceState(
            is_on=True,
            brightness=75,
            current_temperature=21.4,
            humidity=50.0,
            motion_detected=False,
            contact_open=True,
            attributes={"color": "white"},
        )
        self.assertEqual(state.brightness, 75)
        self.assertEqual(state.current_temperature, 21.4)
        self.assertEqual(state.humidity, 50.0)

        data = state.to_dict()
        self.assertTrue(data["is_on"])
        self.assertEqual(data["brightness"], 75)
        self.assertEqual(data["current_temperature"], 21.4)

        restored = DeviceState.from_dict(data)
        self.assertEqual(restored.is_on, state.is_on)
        self.assertEqual(restored.brightness, state.brightness)
        self.assertEqual(restored.current_temperature, state.current_temperature)
        self.assertEqual(restored.attributes, {"color": "white"})

        # Rejection of invalid brightness (>100 or <0 or non-int)
        with self.assertRaises(InvalidDeviceDataError):
            DeviceState(brightness=105)
        with self.assertRaises(InvalidDeviceDataError):
            DeviceState(brightness=-5)

        # Rejection of unrealistic physical temperature
        with self.assertRaises(InvalidDeviceDataError):
            DeviceState(current_temperature=-150.0)
        with self.assertRaises(InvalidDeviceDataError):
            DeviceState(current_temperature=200.0)

        # Rejection of invalid humidity percentage
        with self.assertRaises(InvalidDeviceDataError):
            DeviceState(humidity=120.0)

    def test_room_info_model(self) -> None:
        """Verify RoomInfo model validation and serialization."""
        room = RoomInfo(
            room_id="master_bedroom",
            name="Master Bedroom",
            floor=2,
            zone="Private",
            description="Upstairs master suite",
        )
        self.assertEqual(room.room_id, "master_bedroom")
        self.assertEqual(room.floor, 2)

        data = room.to_dict()
        self.assertEqual(data["room_id"], "master_bedroom")

        restored = RoomInfo.from_dict(data)
        self.assertEqual(restored.name, room.name)
        self.assertEqual(restored.zone, room.zone)

        # Empty room_id or name raises InvalidDeviceDataError
        with self.assertRaises(InvalidDeviceDataError):
            RoomInfo(room_id="", name="Valid Name")
        with self.assertRaises(InvalidDeviceDataError):
            RoomInfo(room_id="valid_id", name="")

    def test_device_model(self) -> None:
        """Verify Device model creation, dictionary round-trip, and properties."""
        room = RoomInfo(room_id="living_room", name="Living Room", floor=1)
        reading = SensorReading(sensor_type="temperature", value=22.0, unit="°C")
        dev = Device(
            device_id="sensor.living_temp",
            name="Living Room Temp",
            category=DeviceCategory.TEMPERATURE_SENSOR,
            room=room,
            capabilities=[DeviceCapability.READ_STATUS, DeviceCapability.READ_SENSOR],
            availability=DeviceAvailability.ONLINE,
            state=DeviceState(current_temperature=22.0),
            sensor_readings={"temperature": reading},
            provider_id="mock_provider",
            manufacturer="Aqara",
            model="WSDCGQ11LM",
        )

        self.assertTrue(dev.is_available)
        data = dev.to_dict()
        self.assertEqual(data["device_id"], "sensor.living_temp")
        self.assertEqual(data["category"], "temperature_sensor")
        self.assertEqual(data["room"]["name"], "Living Room")

        restored = Device.from_dict(data)
        self.assertEqual(restored.device_id, dev.device_id)
        self.assertEqual(restored.category, DeviceCategory.TEMPERATURE_SENSOR)
        self.assertEqual(restored.state.current_temperature, 22.0)
        self.assertEqual(restored.sensor_readings["temperature"].value, 22.0)

        # Empty device_id or empty name raises InvalidDeviceDataError
        with self.assertRaises(InvalidDeviceDataError):
            Device(device_id="", name="Valid", category=DeviceCategory.LIGHT)
        with self.assertRaises(InvalidDeviceDataError):
            Device(device_id="valid", name="", category=DeviceCategory.LIGHT)

    def test_exception_hierarchy(self) -> None:
        """Verify custom exception inheritance and fail-closed errors."""
        self.assertTrue(issubclass(DeviceNotFoundError, EnvironmentError))
        self.assertTrue(issubclass(DuplicateDeviceError, EnvironmentError))
        self.assertTrue(issubclass(RoomNotFoundError, EnvironmentError))
        self.assertTrue(issubclass(ProviderError, EnvironmentError))
        self.assertTrue(issubclass(ProviderTimeoutError, ProviderError))
        self.assertTrue(issubclass(ProviderUnavailableError, ProviderError))
        self.assertTrue(issubclass(InvalidDeviceDataError, EnvironmentError))
        self.assertTrue(issubclass(EnvironmentReadOnlyError, EnvironmentError))


if __name__ == "__main__":
    unittest.main()
