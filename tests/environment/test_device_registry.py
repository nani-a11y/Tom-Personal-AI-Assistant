"""Unit tests for thread-safe DeviceRegistry."""

from __future__ import annotations

import concurrent.futures
import unittest

from openjarvis.environment.models import (
    Device,
    DeviceAvailability,
    DeviceCapability,
    DeviceCategory,
    DeviceNotFoundError,
    DeviceState,
    DuplicateDeviceError,
    RoomInfo,
)
from openjarvis.environment.registry import DeviceRegistry


class TestDeviceRegistry(unittest.TestCase):
    """Test device and room registry operations, filtering, and concurrency."""

    def setUp(self) -> None:
        self.registry = DeviceRegistry()
        self.room_bed = RoomInfo(room_id="bedroom", name="Master Bedroom", floor=2)
        self.room_kit = RoomInfo(room_id="kitchen", name="Kitchen", floor=1)

    def test_register_and_get_device(self) -> None:
        """Register a device and retrieve it by device_id."""
        dev = Device(
            device_id="light.bedroom",
            name="Bedroom Light",
            category=DeviceCategory.LIGHT,
            room=self.room_bed,
        )
        self.registry.register_device(dev)

        retrieved = self.registry.get_device("light.bedroom")
        self.assertIsNotNone(retrieved)
        assert retrieved is not None
        self.assertEqual(retrieved.name, "Bedroom Light")
        self.assertEqual(retrieved.room.name, "Master Bedroom")

        # get_device_or_raise
        self.assertEqual(
            self.registry.get_device_or_raise("light.bedroom").name, "Bedroom Light"
        )

        # Missing device returns None or raises DeviceNotFoundError
        self.assertIsNone(self.registry.get_device("non_existent"))
        with self.assertRaises(DeviceNotFoundError):
            self.registry.get_device_or_raise("non_existent")

    def test_duplicate_device_id_rejected(self) -> None:
        """Registering a device with an existing ID raises DuplicateDeviceError unless allow_update=True."""
        dev1 = Device(
            device_id="light.bedroom",
            name="Bedroom Light 1",
            category=DeviceCategory.LIGHT,
            room=self.room_bed,
        )
        dev2 = Device(
            device_id="light.bedroom",
            name="Bedroom Light 2",
            category=DeviceCategory.LIGHT,
            room=self.room_bed,
        )

        self.registry.register_device(dev1)

        with self.assertRaises(DuplicateDeviceError):
            self.registry.register_device(dev2, allow_update=False)

        # allow_update=True should succeed
        self.registry.register_device(dev2, allow_update=True)
        updated = self.registry.get_device("light.bedroom")
        assert updated is not None
        self.assertEqual(updated.name, "Bedroom Light 2")

    def test_unregister_device(self) -> None:
        """Unregistering a device removes it; non-existent ID raises DeviceNotFoundError."""
        dev = Device(
            device_id="light.kitchen",
            name="Kitchen Light",
            category=DeviceCategory.LIGHT,
            room=self.room_kit,
        )
        self.registry.register_device(dev)
        self.assertIsNotNone(self.registry.get_device("light.kitchen"))

        self.registry.unregister_device("light.kitchen")
        self.assertIsNone(self.registry.get_device("light.kitchen"))

        with self.assertRaises(DeviceNotFoundError):
            self.registry.unregister_device("light.kitchen")

    def test_list_and_filter_devices(self) -> None:
        """Filter devices by category, room_id, and online availability."""
        d1 = Device(
            device_id="light.bedroom",
            name="Bedroom Light",
            category=DeviceCategory.LIGHT,
            room=self.room_bed,
            availability=DeviceAvailability.ONLINE,
        )
        d2 = Device(
            device_id="sensor.bedroom_temp",
            name="Bedroom Temp",
            category=DeviceCategory.TEMPERATURE_SENSOR,
            room=self.room_bed,
            availability=DeviceAvailability.ONLINE,
        )
        d3 = Device(
            device_id="sensor.kitchen_temp",
            name="Kitchen Temp",
            category=DeviceCategory.TEMPERATURE_SENSOR,
            room=self.room_kit,
            availability=DeviceAvailability.OFFLINE,
        )

        self.registry.register_device(d1)
        self.registry.register_device(d2)
        self.registry.register_device(d3)

        # Total list
        all_devs = self.registry.list_devices()
        self.assertEqual(len(all_devs), 3)

        # Filter by category
        lights = self.registry.list_devices(category=DeviceCategory.LIGHT)
        self.assertEqual(len(lights), 1)
        self.assertEqual(lights[0].device_id, "light.bedroom")

        # Filter by room
        kitchen_devs = self.registry.list_devices(room_id="kitchen")
        self.assertEqual(len(kitchen_devs), 1)
        self.assertEqual(kitchen_devs[0].device_id, "sensor.kitchen_temp")

        # Filter by online_only
        online_devs = self.registry.list_devices(online_only=True)
        self.assertEqual(len(online_devs), 2)
        online_temp = self.registry.list_devices(
            category=DeviceCategory.TEMPERATURE_SENSOR, online_only=True
        )
        self.assertEqual(len(online_temp), 1)
        self.assertEqual(online_temp[0].device_id, "sensor.bedroom_temp")

    def test_find_devices_by_name(self) -> None:
        """Search devices by name, id, room, or category substrings."""
        d1 = Device(
            device_id="light.bedroom",
            name="Ceiling Chandelier",
            category=DeviceCategory.LIGHT,
            room=self.room_bed,
        )
        d2 = Device(
            device_id="binary_sensor.front_door",
            name="Entrance Contact",
            category=DeviceCategory.CONTACT_SENSOR,
            room=RoomInfo(room_id="front_door", name="Front Door Area"),
        )
        self.registry.register_device(d1)
        self.registry.register_device(d2)

        self.assertEqual(len(self.registry.find_devices_by_name("chandelier")), 1)
        self.assertEqual(len(self.registry.find_devices_by_name("front_door")), 1)
        self.assertEqual(len(self.registry.find_devices_by_name("bedroom")), 1)
        self.assertEqual(len(self.registry.find_devices_by_name("light")), 1)
        self.assertEqual(len(self.registry.find_devices_by_name("nonexistent")), 0)
        self.assertEqual(len(self.registry.find_devices_by_name("")), 0)

    def test_room_management_and_stats(self) -> None:
        """Verify room registration, stats aggregation, and clear."""
        self.registry.register_room(self.room_bed)
        self.registry.register_room(self.room_kit)
        self.assertEqual(len(self.registry.list_rooms()), 2)
        self.assertEqual(self.registry.get_room("bedroom").name, "Master Bedroom")
        self.assertIsNone(self.registry.get_room("attic"))

        d1 = Device(
            device_id="light.bedroom",
            name="Bedroom Light",
            category=DeviceCategory.LIGHT,
            room=self.room_bed,
            availability=DeviceAvailability.ONLINE,
        )
        d2 = Device(
            device_id="sensor.kitchen_temp",
            name="Kitchen Temp",
            category=DeviceCategory.TEMPERATURE_SENSOR,
            room=self.room_kit,
            availability=DeviceAvailability.OFFLINE,
        )
        self.registry.register_device(d1)
        self.registry.register_device(d2)

        stats = self.registry.get_stats()
        self.assertEqual(stats["total_devices"], 2)
        self.assertEqual(stats["online_devices"], 1)
        self.assertEqual(stats["offline_devices"], 1)
        self.assertEqual(stats["total_rooms"], 2)
        self.assertEqual(stats["categories"]["light"], 1)
        self.assertEqual(stats["categories"]["temperature_sensor"], 1)

        self.registry.clear()
        self.assertEqual(len(self.registry.list_devices()), 0)
        self.assertEqual(len(self.registry.list_rooms()), 0)

    def test_concurrent_registry_access(self) -> None:
        """Verify thread-safe concurrent registration and reads under load."""
        def register_worker(worker_id: int) -> None:
            for i in range(20):
                dev = Device(
                    device_id=f"device_{worker_id}_{i}",
                    name=f"Device {worker_id}-{i}",
                    category=DeviceCategory.GENERIC_SENSOR,
                )
                self.registry.register_device(dev)
                # Read immediately
                _ = self.registry.get_device(f"device_{worker_id}_{i}")

        with concurrent.futures.ThreadPoolExecutor(max_workers=5) as executor:
            futures = [executor.submit(register_worker, w) for w in range(5)]
            for f in concurrent.futures.as_completed(futures):
                f.result()

        stats = self.registry.get_stats()
        self.assertEqual(stats["total_devices"], 100)


if __name__ == "__main__":
    unittest.main()
