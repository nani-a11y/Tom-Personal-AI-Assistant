"""Mock environment provider for testing and development in Stage 11.1.

Simulates:
- Smart lights (bedroom, kitchen)
- Temperature & humidity sensors (living room, bedroom)
- Motion sensors (hallway, backyard)
- Door/window contact sensors (front door, balcony door)
- Device availability states (online, offline, error)

Clearly marked as synthetic/mock simulation (is_mock=True) and never claims
to be real connected hardware.
"""

from __future__ import annotations

import copy
import logging
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from openjarvis.environment.models import (
    Device,
    DeviceAvailability,
    DeviceCapability,
    DeviceCategory,
    DeviceNotFoundError,
    DeviceOfflineError,
    DeviceState,
    EnvironmentReadOnlyError,
    InvalidDeviceDataError,
    ProviderError,
    ProviderTimeoutError,
    ProviderUnavailableError,
    RoomInfo,
    SensorReading,
    UnsupportedDeviceActionError,
)
from openjarvis.environment.provider import BaseEnvironmentProvider

logger = logging.getLogger(__name__)


class MockEnvironmentProvider(BaseEnvironmentProvider):
    """Synthetic smart environment provider for local testing and simulation."""

    def __init__(
        self,
        provider_id: str = "mock_provider",
        provider_name: str = "Mock Smart Environment Provider",
        simulate_timeout: bool = False,
        simulate_unavailable: bool = False,
        simulate_error: bool = False,
    ) -> None:
        self._provider_id = provider_id
        self._provider_name = provider_name
        self.simulate_timeout = simulate_timeout
        self.simulate_unavailable = simulate_unavailable
        self.simulate_error = simulate_error

        # Pre-seed realistic rooms
        self.rooms: Dict[str, RoomInfo] = {
            "bedroom": RoomInfo(room_id="bedroom", name="Master Bedroom", floor=2, zone="Private"),
            "kitchen": RoomInfo(room_id="kitchen", name="Kitchen", floor=1, zone="Living"),
            "living_room": RoomInfo(
                room_id="living_room", name="Living Room", floor=1, zone="Living"
            ),
            "hallway": RoomInfo(room_id="hallway", name="Main Hallway", floor=1, zone="Circulation"),
            "front_door": RoomInfo(
                room_id="front_door", name="Front Entrance", floor=1, zone="Entry"
            ),
            "balcony": RoomInfo(room_id="balcony", name="Balcony", floor=2, zone="Outdoor"),
            "garage": RoomInfo(room_id="garage", name="Garage", floor=1, zone="Utility"),
        }

        # Initialize mock device dictionary
        self._devices: Dict[str, Device] = {}
        self._populate_mock_devices()

    @property
    def provider_id(self) -> str:
        return self._provider_id

    @property
    def provider_name(self) -> str:
        return self._provider_name

    @property
    def is_available(self) -> bool:
        return not self.simulate_unavailable

    @property
    def is_mock(self) -> bool:
        return True

    def _populate_mock_devices(self) -> None:
        """Seed initial realistic mock devices."""
        now = datetime.now(timezone.utc)

        # 1. Bedroom Light (Light, Online, ON, Brightness 80%)
        self._devices["light.bedroom"] = Device(
            device_id="light.bedroom",
            name="Bedroom Ceiling Light",
            category=DeviceCategory.LIGHT,
            room=self.rooms["bedroom"],
            capabilities=[
                DeviceCapability.READ_STATUS,
                DeviceCapability.SET_POWER,
                DeviceCapability.SET_BRIGHTNESS,
            ],
            availability=DeviceAvailability.ONLINE,
            state=DeviceState(
                is_on=True,
                brightness=80,
                attributes={"color_mode": "warm_white", "color_temp_k": 2700},
                last_updated=now,
            ),
            provider_id=self._provider_id,
            manufacturer="Philips",
            model="Hue White Ambiance",
            firmware_version="1.104.2",
            metadata={"source": "mock_simulated"},
            last_seen=now,
        )

        # 2. Kitchen Light (Light, Online, OFF, Brightness 0%)
        self._devices["light.kitchen"] = Device(
            device_id="light.kitchen",
            name="Kitchen Island Light",
            category=DeviceCategory.LIGHT,
            room=self.rooms["kitchen"],
            capabilities=[
                DeviceCapability.READ_STATUS,
                DeviceCapability.SET_POWER,
                DeviceCapability.SET_BRIGHTNESS,
            ],
            availability=DeviceAvailability.ONLINE,
            state=DeviceState(
                is_on=False,
                brightness=0,
                attributes={"color_mode": "cool_white", "color_temp_k": 4000},
                last_updated=now,
            ),
            provider_id=self._provider_id,
            manufacturer="IKEA",
            model="Tradfri E26",
            firmware_version="2.3.050",
            metadata={"source": "mock_simulated"},
            last_seen=now,
        )

        # 3. Living Room Temperature & Humidity Sensor (Online, 23.5°C, 45% humidity)
        self._devices["sensor.living_room_climate"] = Device(
            device_id="sensor.living_room_climate",
            name="Living Room Climate Sensor",
            category=DeviceCategory.TEMPERATURE_SENSOR,
            room=self.rooms["living_room"],
            capabilities=[DeviceCapability.READ_STATUS, DeviceCapability.READ_SENSOR],
            availability=DeviceAvailability.ONLINE,
            state=DeviceState(
                current_temperature=23.5,
                humidity=45.0,
                attributes={"battery_level": 92},
                last_updated=now,
            ),
            sensor_readings={
                "temperature": SensorReading(
                    sensor_type="temperature",
                    value=23.5,
                    unit="°C",
                    timestamp=now,
                    confidence=1.0,
                ),
                "humidity": SensorReading(
                    sensor_type="humidity",
                    value=45.0,
                    unit="%",
                    timestamp=now,
                    confidence=1.0,
                ),
            },
            provider_id=self._provider_id,
            manufacturer="Aqara",
            model="WSDCGQ11LM",
            firmware_version="2019-12-05",
            metadata={"source": "mock_simulated"},
            last_seen=now,
        )

        # 4. Bedroom Temperature Sensor (Online, 21.0°C)
        self._devices["sensor.bedroom_temp"] = Device(
            device_id="sensor.bedroom_temp",
            name="Bedroom Temperature Sensor",
            category=DeviceCategory.TEMPERATURE_SENSOR,
            room=self.rooms["bedroom"],
            capabilities=[DeviceCapability.READ_STATUS, DeviceCapability.READ_SENSOR],
            availability=DeviceAvailability.ONLINE,
            state=DeviceState(
                current_temperature=21.0,
                attributes={"battery_level": 88},
                last_updated=now,
            ),
            sensor_readings={
                "temperature": SensorReading(
                    sensor_type="temperature",
                    value=21.0,
                    unit="°C",
                    timestamp=now,
                    confidence=1.0,
                ),
            },
            provider_id=self._provider_id,
            manufacturer="Sonoff",
            model="SNZB-02D",
            firmware_version="1.0.8",
            metadata={"source": "mock_simulated"},
            last_seen=now,
        )

        # 5. Hallway Motion Sensor (Online, Motion Detected = True)
        self._devices["binary_sensor.hallway_motion"] = Device(
            device_id="binary_sensor.hallway_motion",
            name="Hallway Motion Detector",
            category=DeviceCategory.MOTION_SENSOR,
            room=self.rooms["hallway"],
            capabilities=[DeviceCapability.READ_STATUS, DeviceCapability.READ_SENSOR],
            availability=DeviceAvailability.ONLINE,
            state=DeviceState(
                motion_detected=True,
                attributes={"illuminance_lux": 15, "battery_level": 75},
                last_updated=now,
            ),
            sensor_readings={
                "motion": SensorReading(
                    sensor_type="motion",
                    value=True,
                    unit=None,
                    timestamp=now,
                    confidence=1.0,
                ),
            },
            provider_id=self._provider_id,
            manufacturer="Philips",
            model="Hue Indoor Motion Sensor",
            firmware_version="2.0.1",
            metadata={"source": "mock_simulated"},
            last_seen=now,
        )

        # 6. Front Door Contact Sensor (Online, Closed: contact_open = False)
        self._devices["binary_sensor.front_door"] = Device(
            device_id="binary_sensor.front_door",
            name="Front Door Contact Sensor",
            category=DeviceCategory.CONTACT_SENSOR,
            room=self.rooms["front_door"],
            capabilities=[DeviceCapability.READ_STATUS, DeviceCapability.READ_SENSOR],
            availability=DeviceAvailability.ONLINE,
            state=DeviceState(
                contact_open=False,
                attributes={"tamper": False, "battery_level": 95},
                last_updated=now,
            ),
            sensor_readings={
                "contact": SensorReading(
                    sensor_type="contact",
                    value=False,
                    unit=None,
                    timestamp=now,
                    confidence=1.0,
                ),
            },
            provider_id=self._provider_id,
            manufacturer="Eve",
            model="Door & Window",
            firmware_version="3.2.1",
            metadata={"source": "mock_simulated"},
            last_seen=now,
        )

        # 7. Balcony Door Contact Sensor (Online, Open: contact_open = True)
        self._devices["binary_sensor.balcony_door"] = Device(
            device_id="binary_sensor.balcony_door",
            name="Balcony Door Contact Sensor",
            category=DeviceCategory.CONTACT_SENSOR,
            room=self.rooms["balcony"],
            capabilities=[DeviceCapability.READ_STATUS, DeviceCapability.READ_SENSOR],
            availability=DeviceAvailability.ONLINE,
            state=DeviceState(
                contact_open=True,
                attributes={"tamper": False, "battery_level": 82},
                last_updated=now,
            ),
            sensor_readings={
                "contact": SensorReading(
                    sensor_type="contact",
                    value=True,
                    unit=None,
                    timestamp=now,
                    confidence=1.0,
                ),
            },
            provider_id=self._provider_id,
            manufacturer="Aqara",
            model="MCCGQ11LM",
            firmware_version="1.0.3",
            metadata={"source": "mock_simulated"},
            last_seen=now,
        )

        # 8. Garage Sensor (Offline / Disconnected)
        self._devices["sensor.garage_temp"] = Device(
            device_id="sensor.garage_temp",
            name="Garage Climate Sensor",
            category=DeviceCategory.TEMPERATURE_SENSOR,
            room=self.rooms["garage"],
            capabilities=[DeviceCapability.READ_STATUS, DeviceCapability.READ_SENSOR],
            availability=DeviceAvailability.OFFLINE,
            state=DeviceState(
                current_temperature=None,
                attributes={"battery_level": 0, "offline_reason": "battery_depleted"},
                last_updated=now,
            ),
            sensor_readings={},
            provider_id=self._provider_id,
            manufacturer="Generic",
            model="BLE-Temp-01",
            firmware_version="0.9",
            metadata={"source": "mock_simulated"},
            last_seen=now,
        )

    def _check_simulation_failures(self) -> None:
        """Trigger simulated failure modes if configured."""
        if self.simulate_unavailable:
            raise ProviderUnavailableError(
                f"Mock provider '{self._provider_id}' is simulated as offline/unavailable."
            )
        if self.simulate_timeout:
            raise ProviderTimeoutError(
                f"Communication with mock provider '{self._provider_id}' timed out after simulated limit."
            )
        if self.simulate_error:
            raise ProviderError(
                f"Mock provider '{self._provider_id}' encountered a simulated protocol error."
            )

    def discover_devices(self) -> List[Device]:
        """Discover mock devices."""
        self._check_simulation_failures()
        return [copy.deepcopy(dev) for dev in self._devices.values()]

    def get_device_status(self, device_id: str) -> Device:
        """Retrieve status of a mock device."""
        self._check_simulation_failures()
        if device_id not in self._devices:
            raise DeviceNotFoundError(
                f"Device '{device_id}' was not found in mock provider '{self._provider_id}'."
            )
        return copy.deepcopy(self._devices[device_id])

    def get_sensor_reading(self, device_id: str, sensor_type: str) -> SensorReading:
        """Retrieve specific sensor reading from a mock device."""
        self._check_simulation_failures()
        if device_id not in self._devices:
            raise DeviceNotFoundError(
                f"Device '{device_id}' was not found in mock provider '{self._provider_id}'."
            )
        dev = self._devices[device_id]
        if dev.availability != DeviceAvailability.ONLINE:
            raise ProviderUnavailableError(
                f"Device '{device_id}' is currently {dev.availability.value}; cannot read sensor."
            )
        if sensor_type not in dev.sensor_readings:
            raise InvalidDeviceDataError(
                f"Device '{device_id}' does not provide a sensor reading for '{sensor_type}'."
            )
        return copy.deepcopy(dev.sensor_readings[sensor_type])

    def health_check(self) -> bool:
        """Health check returning True unless simulated unavailable/error."""
        if self.simulate_unavailable or self.simulate_error:
            return False
        return True

    def set_device_availability(self, device_id: str, availability: DeviceAvailability) -> None:
        """Helper to dynamically change availability during test scenarios."""
        if device_id in self._devices:
            self._devices[device_id].availability = availability

    def update_mock_reading(
        self,
        device_id: str,
        sensor_type: str,
        value: Any,
        unit: Optional[str] = None,
    ) -> None:
        """Helper to dynamically change sensor readings during tests."""
        if device_id in self._devices:
            dev = self._devices[device_id]
            now = datetime.now(timezone.utc)
            dev.sensor_readings[sensor_type] = SensorReading(
                sensor_type=sensor_type,
                value=value,
                unit=unit,
                timestamp=now,
            )
            if sensor_type == "temperature" and isinstance(value, (int, float)):
                dev.state.current_temperature = float(value)
            elif sensor_type == "motion" and isinstance(value, bool):
                dev.state.motion_detected = value
            elif sensor_type == "contact" and isinstance(value, bool):
                dev.state.contact_open = value
            elif sensor_type == "humidity" and isinstance(value, (int, float)):
                dev.state.humidity = float(value)
            dev.state.last_updated = now

    def execute_action(
        self, device_id: str, action: str, params: Optional[Dict[str, Any]] = None
    ) -> DeviceState:
        """Execute an allowlisted smart light control action on a mock device.

        Supported actions:
        - turn_on: optionally accepts brightness in params (0..100)
        - turn_off: turns off light, sets brightness to 0
        - set_brightness: requires brightness in params (0..100)

        Raises:
            ProviderUnavailableError / ProviderTimeoutError / ProviderError: On simulated failures.
            DeviceNotFoundError: If device_id is unknown.
            DeviceOfflineError: If device is offline or unavailable.
            UnsupportedDeviceActionError: If device is not a light or action is not allowlisted.
            InvalidDeviceDataError: If parameters are invalid or out of bounds.
        """
        self._check_simulation_failures()

        if device_id not in self._devices:
            raise DeviceNotFoundError(
                f"Device '{device_id}' was not found in mock provider '{self._provider_id}'."
            )

        dev = self._devices[device_id]

        if dev.availability != DeviceAvailability.ONLINE:
            raise DeviceOfflineError(
                f"Cannot execute '{action}' on device '{device_id}': device is {dev.availability.value}."
            )

        if dev.category != DeviceCategory.LIGHT:
            raise UnsupportedDeviceActionError(
                f"State-changing control is only supported for lights in Stage 11.2; "
                f"device '{device_id}' has category '{dev.category.value}'."
            )

        act_clean = action.lower().strip()
        parameters = params if params is not None else {}

        allowed_param_keys = {"brightness"}
        unexpected_keys = set(parameters.keys()) - allowed_param_keys
        if unexpected_keys:
            raise InvalidDeviceDataError(
                f"Unexpected parameters for action '{act_clean}': {unexpected_keys}. "
                f"Only {allowed_param_keys} are allowed."
            )

        now = datetime.now(timezone.utc)

        if act_clean == "turn_on":
            dev.state.is_on = True
            if "brightness" in parameters:
                raw_b = parameters["brightness"]
                if not isinstance(raw_b, int) or isinstance(raw_b, bool) or not (0 <= raw_b <= 100):
                    raise InvalidDeviceDataError(
                        f"Brightness must be an integer between 0 and 100, got: {raw_b}."
                    )
                dev.state.brightness = raw_b
            elif dev.state.brightness is None or dev.state.brightness == 0:
                dev.state.brightness = 100
            dev.state.last_updated = now
            dev.last_seen = now
            return copy.deepcopy(dev.state)

        elif act_clean == "turn_off":
            dev.state.is_on = False
            dev.state.brightness = 0
            dev.state.last_updated = now
            dev.last_seen = now
            return copy.deepcopy(dev.state)

        elif act_clean == "set_brightness":
            if "brightness" not in parameters:
                raise InvalidDeviceDataError("Action 'set_brightness' requires a 'brightness' parameter.")
            raw_b = parameters["brightness"]
            if not isinstance(raw_b, int) or isinstance(raw_b, bool) or not (0 <= raw_b <= 100):
                raise InvalidDeviceDataError(
                    f"Brightness must be an integer between 0 and 100, got: {raw_b}."
                )
            dev.state.brightness = raw_b
            dev.state.is_on = raw_b > 0
            dev.state.last_updated = now
            dev.last_seen = now
            return copy.deepcopy(dev.state)

        else:
            raise UnsupportedDeviceActionError(
                f"Action '{action}' is not supported for device '{device_id}'. "
                f"Supported actions are: turn_on, turn_off, set_brightness."
            )


__all__ = ["MockEnvironmentProvider"]
