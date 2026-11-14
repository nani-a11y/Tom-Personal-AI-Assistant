"""Typed data models and custom exceptions for smart environment subsystem.

Defines:
- DeviceCategory, DeviceCapability, DeviceAvailability enums
- SensorReading, DeviceState, RoomInfo, Device dataclasses
- Subsystem-specific exceptions enforcing fail-closed semantics and read-only safety
"""

from __future__ import annotations

import enum
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Union


class DeviceCategory(str, enum.Enum):
    """Categorization of smart environment devices."""

    LIGHT = "light"
    TEMPERATURE_SENSOR = "temperature_sensor"
    MOTION_SENSOR = "motion_sensor"
    CONTACT_SENSOR = "contact_sensor"
    HUMIDITY_SENSOR = "humidity_sensor"
    THERMOSTAT = "thermostat"
    SWITCH = "switch"
    GENERIC_SENSOR = "generic_sensor"


class DeviceCapability(str, enum.Enum):
    """Capabilities supported by smart environment devices."""

    READ_STATUS = "read_status"
    READ_SENSOR = "read_sensor"
    SET_POWER = "set_power"
    SET_BRIGHTNESS = "set_brightness"
    SET_TEMPERATURE = "set_temperature"


class DeviceActionType(str, enum.Enum):
    """Supported state-changing actions for smart environment devices."""

    TURN_ON = "turn_on"
    TURN_OFF = "turn_off"
    SET_BRIGHTNESS = "set_brightness"


class DeviceAvailability(str, enum.Enum):
    """Availability and connectivity status of smart environment devices."""

    ONLINE = "online"
    OFFLINE = "offline"
    UNAVAILABLE = "unavailable"
    ERROR = "error"


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class EnvironmentError(Exception):
    """Base exception for all smart environment operations."""


class DeviceNotFoundError(EnvironmentError):
    """Raised when a requested device cannot be found."""


class DuplicateDeviceError(EnvironmentError):
    """Raised when attempting to register a device with an existing device_id."""


class RoomNotFoundError(EnvironmentError):
    """Raised when a requested room cannot be found."""


class ProviderError(EnvironmentError):
    """Base exception for environment provider failures."""


class ProviderTimeoutError(ProviderError):
    """Raised when a provider operation times out."""


class ProviderUnavailableError(ProviderError):
    """Raised when an environment provider is unavailable or disconnected."""


class ProviderConfigurationError(ProviderError):
    """Raised when an environment provider is improperly configured or an unsafe endpoint is specified."""


class InvalidDeviceDataError(EnvironmentError):
    """Raised when provider data fails schema or bounds validation."""


class EnvironmentReadOnlyError(EnvironmentError):
    """Raised when a state-changing action is attempted during read-only Stage 11.1."""


class EnvironmentAuthorizationError(EnvironmentError):
    """Base exception for authorization and token validation failures."""


class EnvironmentTokenRequiredError(EnvironmentAuthorizationError):
    """Raised when a state-changing device action lacks an authenticated token."""


class EnvironmentTokenExpiredError(EnvironmentAuthorizationError):
    """Raised when an authorization token or pending action has expired."""


class EnvironmentTokenMismatchError(EnvironmentAuthorizationError):
    """Raised when a token target, action_type, or action_id does not match the requested action."""


class EnvironmentTokenReplayError(EnvironmentAuthorizationError):
    """Raised when an authorization token or action_id has already been consumed."""


class EnvironmentParameterTamperingError(EnvironmentAuthorizationError):
    """Raised when action parameters do not match the authorized fingerprint."""


class BooleanConfirmationRejectedError(EnvironmentAuthorizationError):
    """Raised when a caller attempts a boolean confirmation bypass."""


class UnsupportedDeviceActionError(EnvironmentError):
    """Raised when an action is unsupported by the device category or capability."""


class DeviceOfflineError(EnvironmentError):
    """Raised when attempting to control an offline or unavailable device."""


class DeviceVerificationError(EnvironmentError):
    """Raised when post-action state re-read does not verify the requested state."""


# ---------------------------------------------------------------------------
# Data Models
# ---------------------------------------------------------------------------


@dataclass
class SensorReading:
    """Individual sensor reading with timestamp, unit, and validation."""

    sensor_type: str
    value: Union[float, int, bool, str]
    unit: Optional[str] = None
    timestamp: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    confidence: float = 1.0
    error: Optional[str] = None

    def __post_init__(self) -> None:
        if not self.sensor_type or not str(self.sensor_type).strip():
            raise InvalidDeviceDataError("SensorReading sensor_type must be a non-empty string.")

        if self.timestamp.tzinfo is None:
            self.timestamp = self.timestamp.replace(tzinfo=timezone.utc)

        if not (0.0 <= self.confidence <= 1.0):
            raise InvalidDeviceDataError(
                f"SensorReading confidence must be between 0.0 and 1.0, got {self.confidence}."
            )

    def to_dict(self) -> Dict[str, Any]:
        """Convert reading to dictionary representation."""
        return {
            "sensor_type": self.sensor_type,
            "value": self.value,
            "unit": self.unit,
            "timestamp": self.timestamp.isoformat(),
            "confidence": self.confidence,
            "error": self.error,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> SensorReading:
        """Construct SensorReading from dictionary data."""
        if not isinstance(data, dict):
            raise InvalidDeviceDataError("SensorReading data must be a dictionary.")

        ts = data.get("timestamp")
        if isinstance(ts, str):
            try:
                parsed_ts = datetime.fromisoformat(ts)
            except ValueError as exc:
                raise InvalidDeviceDataError(f"Invalid timestamp format: {ts}") from exc
        elif isinstance(ts, datetime):
            parsed_ts = ts
        else:
            parsed_ts = datetime.now(timezone.utc)

        return cls(
            sensor_type=data.get("sensor_type", ""),
            value=data.get("value", 0.0),
            unit=data.get("unit"),
            timestamp=parsed_ts,
            confidence=float(data.get("confidence", 1.0)),
            error=data.get("error"),
        )


@dataclass
class DeviceState:
    """Current functional state of a device."""

    is_on: Optional[bool] = None
    brightness: Optional[int] = None
    target_temperature: Optional[float] = None
    current_temperature: Optional[float] = None
    motion_detected: Optional[bool] = None
    contact_open: Optional[bool] = None
    humidity: Optional[float] = None
    attributes: Dict[str, Any] = field(default_factory=dict)
    last_updated: datetime = field(default_factory=lambda: datetime.now(timezone.utc))

    def __post_init__(self) -> None:
        if self.last_updated.tzinfo is None:
            self.last_updated = self.last_updated.replace(tzinfo=timezone.utc)

        if self.brightness is not None:
            if not isinstance(self.brightness, int) or not (0 <= self.brightness <= 100):
                raise InvalidDeviceDataError(
                    f"Device brightness must be an integer between 0 and 100, got {self.brightness}."
                )

        if self.current_temperature is not None:
            if not isinstance(self.current_temperature, (int, float)) or not (-60.0 <= self.current_temperature <= 120.0):
                raise InvalidDeviceDataError(
                    f"Current temperature outside realistic physical bounds (-60°C to 120°C): {self.current_temperature}."
                )

        if self.humidity is not None:
            if not isinstance(self.humidity, (int, float)) or not (0.0 <= self.humidity <= 100.0):
                raise InvalidDeviceDataError(
                    f"Humidity percentage must be between 0.0 and 100.0, got {self.humidity}."
                )

    def to_dict(self) -> Dict[str, Any]:
        """Convert state to dictionary representation."""
        return {
            "is_on": self.is_on,
            "brightness": self.brightness,
            "target_temperature": self.target_temperature,
            "current_temperature": self.current_temperature,
            "motion_detected": self.motion_detected,
            "contact_open": self.contact_open,
            "humidity": self.humidity,
            "attributes": dict(self.attributes),
            "last_updated": self.last_updated.isoformat(),
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> DeviceState:
        """Construct DeviceState from dictionary data."""
        if not isinstance(data, dict):
            raise InvalidDeviceDataError("DeviceState data must be a dictionary.")

        ts = data.get("last_updated")
        if isinstance(ts, str):
            try:
                parsed_ts = datetime.fromisoformat(ts)
            except ValueError as exc:
                raise InvalidDeviceDataError(f"Invalid timestamp format: {ts}") from exc
        elif isinstance(ts, datetime):
            parsed_ts = ts
        else:
            parsed_ts = datetime.now(timezone.utc)

        return cls(
            is_on=data.get("is_on"),
            brightness=data.get("brightness"),
            target_temperature=data.get("target_temperature"),
            current_temperature=data.get("current_temperature"),
            motion_detected=data.get("motion_detected"),
            contact_open=data.get("contact_open"),
            humidity=data.get("humidity"),
            attributes=data.get("attributes", {}),
            last_updated=parsed_ts,
        )


@dataclass
class RoomInfo:
    """Metadata representing a physical room or location."""

    room_id: str
    name: str
    floor: Optional[int] = None
    zone: Optional[str] = None
    description: Optional[str] = None

    def __post_init__(self) -> None:
        if not self.room_id or not str(self.room_id).strip():
            raise InvalidDeviceDataError("RoomInfo room_id must be a non-empty string.")
        if not self.name or not str(self.name).strip():
            raise InvalidDeviceDataError("RoomInfo name must be a non-empty string.")

    def to_dict(self) -> Dict[str, Any]:
        """Convert RoomInfo to dictionary representation."""
        return {
            "room_id": self.room_id,
            "name": self.name,
            "floor": self.floor,
            "zone": self.zone,
            "description": self.description,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> RoomInfo:
        """Construct RoomInfo from dictionary data."""
        if not isinstance(data, dict):
            raise InvalidDeviceDataError("RoomInfo data must be a dictionary.")
        return cls(
            room_id=data.get("room_id", ""),
            name=data.get("name", ""),
            floor=data.get("floor"),
            zone=data.get("zone"),
            description=data.get("description"),
        )


@dataclass
class Device:
    """Full representation of a smart environment device."""

    device_id: str
    name: str
    category: DeviceCategory
    room: Optional[RoomInfo] = None
    capabilities: List[DeviceCapability] = field(default_factory=list)
    availability: DeviceAvailability = DeviceAvailability.ONLINE
    state: DeviceState = field(default_factory=DeviceState)
    sensor_readings: Dict[str, SensorReading] = field(default_factory=dict)
    provider_id: str = ""
    manufacturer: Optional[str] = None
    model: Optional[str] = None
    firmware_version: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)
    last_seen: datetime = field(default_factory=lambda: datetime.now(timezone.utc))

    def __post_init__(self) -> None:
        if not self.device_id or not str(self.device_id).strip():
            raise InvalidDeviceDataError("Device device_id must be a non-empty string.")
        if not self.name or not str(self.name).strip():
            raise InvalidDeviceDataError("Device name must be a non-empty string.")
        if not isinstance(self.category, DeviceCategory):
            try:
                self.category = DeviceCategory(self.category)
            except Exception as exc:
                raise InvalidDeviceDataError(f"Invalid device category: {self.category}") from exc
        if not isinstance(self.availability, DeviceAvailability):
            try:
                self.availability = DeviceAvailability(self.availability)
            except Exception as exc:
                raise InvalidDeviceDataError(f"Invalid device availability: {self.availability}") from exc

        if self.last_seen.tzinfo is None:
            self.last_seen = self.last_seen.replace(tzinfo=timezone.utc)

    @property
    def is_available(self) -> bool:
        """Return True if device is currently online."""
        return self.availability == DeviceAvailability.ONLINE

    def to_dict(self) -> Dict[str, Any]:
        """Convert Device to dictionary representation."""
        return {
            "device_id": self.device_id,
            "name": self.name,
            "category": self.category.value,
            "room": self.room.to_dict() if self.room else None,
            "capabilities": [c.value for c in self.capabilities],
            "availability": self.availability.value,
            "state": self.state.to_dict(),
            "sensor_readings": {k: v.to_dict() for k, v in self.sensor_readings.items()},
            "provider_id": self.provider_id,
            "manufacturer": self.manufacturer,
            "model": self.model,
            "firmware_version": self.firmware_version,
            "metadata": dict(self.metadata),
            "last_seen": self.last_seen.isoformat(),
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> Device:
        """Construct Device from dictionary data."""
        if not isinstance(data, dict):
            raise InvalidDeviceDataError("Device data must be a dictionary.")

        room_data = data.get("room")
        room = RoomInfo.from_dict(room_data) if room_data else None

        raw_caps = data.get("capabilities", [])
        caps: List[DeviceCapability] = []
        for c in raw_caps:
            try:
                caps.append(DeviceCapability(c) if isinstance(c, str) else c)
            except ValueError:
                pass

        state_data = data.get("state")
        state = DeviceState.from_dict(state_data) if state_data else DeviceState()

        readings_data = data.get("sensor_readings", {})
        readings: Dict[str, SensorReading] = {}
        if isinstance(readings_data, dict):
            for k, v in readings_data.items():
                if isinstance(v, dict):
                    readings[k] = SensorReading.from_dict(v)
                elif isinstance(v, SensorReading):
                    readings[k] = v

        ts = data.get("last_seen")
        if isinstance(ts, str):
            try:
                parsed_ts = datetime.fromisoformat(ts)
            except ValueError as exc:
                raise InvalidDeviceDataError(f"Invalid timestamp format: {ts}") from exc
        elif isinstance(ts, datetime):
            parsed_ts = ts
        else:
            parsed_ts = datetime.now(timezone.utc)

        return cls(
            device_id=data.get("device_id", ""),
            name=data.get("name", ""),
            category=DeviceCategory(data.get("category", DeviceCategory.GENERIC_SENSOR)),
            room=room,
            capabilities=caps,
            availability=DeviceAvailability(data.get("availability", DeviceAvailability.ONLINE)),
            state=state,
            sensor_readings=readings,
            provider_id=data.get("provider_id", ""),
            manufacturer=data.get("manufacturer"),
            model=data.get("model"),
            firmware_version=data.get("firmware_version"),
            metadata=data.get("metadata", {}),
            last_seen=parsed_ts,
        )


@dataclass
class DeviceActionRequest:
    """Request to perform a state-changing action on a device."""

    device_id: str
    action_type: Union[DeviceActionType, str]
    parameters: Dict[str, Any] = field(default_factory=dict)
    auth_token: Any = None
    action_id: Optional[str] = None
    description: Optional[str] = None
    timestamp: datetime = field(default_factory=lambda: datetime.now(timezone.utc))

    def __post_init__(self) -> None:
        if not self.device_id or not str(self.device_id).strip():
            raise InvalidDeviceDataError("DeviceActionRequest device_id must be non-empty.")
        if self.timestamp.tzinfo is None:
            self.timestamp = self.timestamp.replace(tzinfo=timezone.utc)


@dataclass
class DeviceActionResult:
    """Outcome of an authorized device control action execution."""

    success: bool
    device_id: str
    action_type: str
    parameters: Dict[str, Any]
    verified: bool
    before_state: Optional[Dict[str, Any]] = None
    after_state: Optional[Dict[str, Any]] = None
    message: str = ""
    error: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        """Convert result to dictionary representation."""
        return {
            "success": self.success,
            "device_id": self.device_id,
            "action_type": self.action_type,
            "parameters": dict(self.parameters),
            "verified": self.verified,
            "before_state": self.before_state,
            "after_state": self.after_state,
            "message": self.message,
            "error": self.error,
            "metadata": dict(self.metadata),
        }


__all__ = [
    "BooleanConfirmationRejectedError",
    "ContactSensorState" if False else "Device",
    "DeviceActionRequest",
    "DeviceActionResult",
    "DeviceActionType",
    "DeviceAvailability",
    "DeviceCapability",
    "DeviceCategory",
    "DeviceNotFoundError",
    "DeviceOfflineError",
    "DeviceState",
    "DeviceVerificationError",
    "DuplicateDeviceError",
    "EnvironmentAuthorizationError",
    "EnvironmentError",
    "EnvironmentParameterTamperingError",
    "EnvironmentReadOnlyError",
    "EnvironmentTokenExpiredError",
    "EnvironmentTokenMismatchError",
    "EnvironmentTokenReplayError",
    "EnvironmentTokenRequiredError",
    "InvalidDeviceDataError",
    "ProviderError",
    "ProviderConfigurationError",
    "ProviderTimeoutError",
    "ProviderUnavailableError",
    "RoomInfo",
    "RoomNotFoundError",
    "SensorReading",
    "UnsupportedDeviceActionError",
]
