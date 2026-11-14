"""Device and room registry for smart environment subsystem.

Thread-safe registry tracking all discovered devices, rooms, and capabilities.
Guarantees duplicate device ID rejection and safe category/room filtering.
"""

from __future__ import annotations

import copy
import logging
import threading
from typing import Any, Dict, List, Optional

from openjarvis.environment.models import (
    Device,
    DeviceAvailability,
    DeviceCategory,
    DeviceNotFoundError,
    DuplicateDeviceError,
    RoomInfo,
)

logger = logging.getLogger(__name__)


class DeviceRegistry:
    """Thread-safe in-memory registry of smart environment devices and rooms."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._devices: Dict[str, Device] = {}
        self._rooms: Dict[str, RoomInfo] = {}

    def register_room(self, room: RoomInfo) -> None:
        """Register or update a room definition.

        Args:
            room: RoomInfo instance.
        """
        with self._lock:
            self._rooms[room.room_id] = copy.deepcopy(room)

    def get_room(self, room_id: str) -> Optional[RoomInfo]:
        """Retrieve room by ID, or None if not found."""
        with self._lock:
            room = self._rooms.get(room_id)
            return copy.deepcopy(room) if room else None

    def list_rooms(self) -> List[RoomInfo]:
        """Return list of all registered rooms."""
        with self._lock:
            return [copy.deepcopy(r) for r in self._rooms.values()]

    def register_device(self, device: Device, allow_update: bool = False) -> None:
        """Register a device in the registry.

        Args:
            device: Device to register.
            allow_update: If True, overwrites an existing device with same device_id.
                          If False, raises DuplicateDeviceError.

        Raises:
            DuplicateDeviceError: If device_id already registered and allow_update=False.
        """
        with self._lock:
            dev_id = device.device_id
            if dev_id in self._devices and not allow_update:
                raise DuplicateDeviceError(
                    f"Device with ID '{dev_id}' is already registered in DeviceRegistry."
                )

            # Auto-register room if provided and not yet tracked
            if device.room and device.room.room_id not in self._rooms:
                self._rooms[device.room.room_id] = copy.deepcopy(device.room)

            self._devices[dev_id] = copy.deepcopy(device)
            logger.debug(
                "Registered device '%s' (category=%s, room=%s)",
                dev_id,
                device.category.value,
                device.room.name if device.room else "None",
            )

    def unregister_device(self, device_id: str) -> None:
        """Remove a device from registry.

        Raises:
            DeviceNotFoundError: If device_id does not exist.
        """
        with self._lock:
            if device_id not in self._devices:
                raise DeviceNotFoundError(
                    f"Cannot unregister: Device '{device_id}' does not exist in registry."
                )
            del self._devices[device_id]

    def get_device(self, device_id: str) -> Optional[Device]:
        """Retrieve a device by ID, or None if not found."""
        with self._lock:
            dev = self._devices.get(device_id)
            return copy.deepcopy(dev) if dev else None

    def get_device_or_raise(self, device_id: str) -> Device:
        """Retrieve a device by ID, or raise DeviceNotFoundError."""
        with self._lock:
            dev = self._devices.get(device_id)
            if not dev:
                raise DeviceNotFoundError(f"Device '{device_id}' was not found in registry.")
            return copy.deepcopy(dev)

    def list_devices(
        self,
        category: Optional[DeviceCategory] = None,
        room_id: Optional[str] = None,
        online_only: bool = False,
    ) -> List[Device]:
        """List devices matching optional filters.

        Args:
            category: Optional DeviceCategory filter.
            room_id: Optional room ID filter.
            online_only: If True, only returns devices with availability == ONLINE.

        Returns:
            List of matching Device instances.
        """
        with self._lock:
            results: List[Device] = []
            for dev in self._devices.values():
                if category and dev.category != category:
                    continue
                if room_id:
                    if not dev.room or dev.room.room_id.lower() != room_id.lower():
                        continue
                if online_only and dev.availability != DeviceAvailability.ONLINE:
                    continue
                results.append(copy.deepcopy(dev))
            return results

    def find_devices_by_name(self, query: str) -> List[Device]:
        """Search for devices matching query string in name, ID, or room name.

        Args:
            query: Search substring (case-insensitive).

        Returns:
            List of matching Device instances.
        """
        if not query or not query.strip():
            return []

        q = query.strip().lower()
        with self._lock:
            matches: List[Device] = []
            for dev in self._devices.values():
                name_match = q in dev.name.lower()
                id_match = q in dev.device_id.lower()
                room_match = bool(dev.room and q in dev.room.name.lower())
                cat_match = q in dev.category.value.lower()
                if name_match or id_match or room_match or cat_match:
                    matches.append(copy.deepcopy(dev))
            return matches

    def clear(self) -> None:
        """Clear all registered devices and rooms."""
        with self._lock:
            self._devices.clear()
            self._rooms.clear()

    def get_stats(self) -> Dict[str, Any]:
        """Return summary statistics of registered devices."""
        with self._lock:
            total = len(self._devices)
            online = sum(1 for d in self._devices.values() if d.availability == DeviceAvailability.ONLINE)
            categories: Dict[str, int] = {}
            for d in self._devices.values():
                categories[d.category.value] = categories.get(d.category.value, 0) + 1

            return {
                "total_devices": total,
                "online_devices": online,
                "offline_devices": total - online,
                "total_rooms": len(self._rooms),
                "categories": categories,
            }


__all__ = ["DeviceRegistry"]
