"""Abstract base provider interface for smart environment platforms.

Defines the contract for device discovery, status retrieval, and sensor reading.
Provider-specific implementations (e.g. Home Assistant, Zigbee2MQTT, Tuya, Mock)
must adhere strictly to this interface.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional

from openjarvis.environment.models import (
    Device,
    DeviceState,
    EnvironmentReadOnlyError,
    SensorReading,
    UnsupportedDeviceActionError,
)


class BaseEnvironmentProvider(ABC):
    """Abstract interface for smart environment integration providers."""

    @property
    @abstractmethod
    def provider_id(self) -> str:
        """Unique machine identifier for this provider (e.g. 'mock_provider', 'homeassistant')."""

    @property
    @abstractmethod
    def provider_name(self) -> str:
        """Human-readable display name for this provider."""

    @property
    @abstractmethod
    def is_available(self) -> bool:
        """Return True if the provider backend is currently online and reachable."""

    @property
    def is_mock(self) -> bool:
        """Return True if this provider is a synthetic/mock simulation."""
        return False

    @abstractmethod
    def discover_devices(self) -> List[Device]:
        """Discover and return all visible devices from the underlying platform.

        Returns:
            List of typed Device instances.

        Raises:
            ProviderUnavailableError: If the provider is offline or unreachable.
            ProviderTimeoutError: If discovery exceeds communication timeout.
            ProviderError: If the underlying platform returns an error.
        """

    @abstractmethod
    def get_device_status(self, device_id: str) -> Device:
        """Retrieve current state and metadata for a specific device.

        Args:
            device_id: Unique device identifier.

        Returns:
            Current Device instance.

        Raises:
            DeviceNotFoundError: If device_id is unknown to this provider.
            ProviderUnavailableError: If the provider is unreachable.
            ProviderTimeoutError: If the request times out.
            ProviderError: On underlying provider failure.
        """

    @abstractmethod
    def get_sensor_reading(self, device_id: str, sensor_type: str) -> SensorReading:
        """Retrieve latest sensor reading for a specific device and sensor type.

        Args:
            device_id: Unique device identifier.
            sensor_type: Type of sensor (e.g. 'temperature', 'motion', 'contact').

        Returns:
            SensorReading instance.

        Raises:
            DeviceNotFoundError: If device_id is unknown.
            InvalidDeviceDataError: If device does not support the requested sensor.
            ProviderUnavailableError: If provider is unreachable.
            ProviderTimeoutError: If request times out.
            ProviderError: On general failure.
        """

    @abstractmethod
    def health_check(self) -> bool:
        """Perform a quick health check to verify backend connectivity.

        Returns:
            True if healthy, False otherwise.
        """

    def execute_action(
        self, device_id: str, action: str, params: Optional[Dict[str, Any]] = None
    ) -> DeviceState:
        """Attempt to execute an action on a device.

        Base default behavior: unsupported providers must not silently accept control requests.
        """
        raise UnsupportedDeviceActionError(
            f"Provider '{self.provider_id}' does not support executing action '{action}' on device '{device_id}'."
        )


__all__ = ["BaseEnvironmentProvider"]
