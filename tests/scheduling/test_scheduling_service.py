"""Unit tests for TravelAwareSchedulingService integration."""

from __future__ import annotations

import unittest
from datetime import datetime, timedelta, timezone
from unittest.mock import MagicMock, patch

from openjarvis.automation.permissions import HumanInteractiveToken
from openjarvis.navigation.models import (
    DestinationNotFoundError,
    Location,
    ProviderUnavailableError,
    RouteResult,
    RoutingNotAvailableError,
    TravelMode,
)
from openjarvis.navigation.service import NavigationService
from openjarvis.scheduling.conflict_detector import ConflictDetector
from openjarvis.scheduling.models import ConflictType, ScheduleEntry
from openjarvis.scheduling.service import TravelAwareSchedulingService
from openjarvis.situational.tasks import TaskItem, TomTaskManager


class TestSchedulingService(unittest.TestCase):
    """Tests for TravelAwareSchedulingService."""

    def setUp(self) -> None:
        self.mock_task_mgr = MagicMock(spec=TomTaskManager)
        self.mock_nav_service = MagicMock(spec=NavigationService)
        self.mock_detector = ConflictDetector()

        self.service = TravelAwareSchedulingService(
            task_manager=self.mock_task_mgr,
            navigation_service=self.mock_nav_service,
            conflict_detector=self.mock_detector,
            default_buffer_minutes=5.0,
            default_travel_mode=TravelMode.DRIVING,
        )

    def test_parse_task_with_explicit_metadata(self) -> None:
        task = TaskItem(
            id="t1",
            prompt="Doctor appointment",
            status="active",
            priority="high",
            metadata={
                "is_appointment": True,
                "start_time": "2026-11-05T14:00:00+00:00",
                "end_time": "2026-11-05T15:00:00+00:00",
                "location": "City Clinic",
            },
        )
        entry = self.service.parse_task_to_schedule_entry(task)
        self.assertIsNotNone(entry)
        assert entry is not None
        self.assertEqual(entry.id, "t1")
        self.assertEqual(entry.title, "Doctor appointment")
        self.assertEqual(entry.location, "City Clinic")
        self.assertTrue(entry.is_appointment)
        self.assertEqual(entry.duration_minutes, 60.0)

    def test_parse_task_with_prompt_regex_and_deadline(self) -> None:
        # Prompt contains meeting keyword and location 'at Parul University'
        task = TaskItem(
            id="t2",
            prompt="Attend meeting at Parul University with faculty",
            status="active",
            priority="medium",
            deadline="2026-11-05T10:00:00+00:00",
            metadata={"duration_minutes": 90},
        )
        entry = self.service.parse_task_to_schedule_entry(task)
        self.assertIsNotNone(entry)
        assert entry is not None
        self.assertEqual(entry.id, "t2")
        self.assertTrue(entry.is_appointment)
        self.assertIn("Parul University", str(entry.location))
        self.assertEqual(entry.duration_minutes, 90.0)

    def test_parse_task_non_appointment_task(self) -> None:
        # Regular non-appointment task (e.g. buying coffee)
        task = TaskItem(
            id="t3",
            prompt="Buy groceries from supermarket",
            status="active",
            priority="low",
            deadline="2026-11-05T18:00:00+00:00",
            metadata={},
        )
        entry = self.service.parse_task_to_schedule_entry(task)
        self.assertIsNotNone(entry)
        assert entry is not None
        self.assertFalse(entry.is_appointment)

    def test_parse_task_no_temporal_data_returns_none(self) -> None:
        task = TaskItem(
            id="t4",
            prompt="General thought or unscheduled note",
            status="active",
            priority="low",
            metadata={},
        )
        entry = self.service.parse_task_to_schedule_entry(task)
        self.assertIsNone(entry)

    def test_estimate_travel_successful(self) -> None:
        from openjarvis.navigation.models import NavigationStatus
        loc_a = Location(display_name="Office", latitude=22.3, longitude=73.2)
        loc_b = Location(display_name="Airport", latitude=22.33, longitude=73.22)
        mock_route = RouteResult(
            origin=loc_a,
            destination=loc_b,
            travel_mode=TravelMode.DRIVING,
            segments=[],
            total_distance_meters=25000.0,
            total_duration_seconds=1800.0,
            provider_id="mock",
            status=NavigationStatus.AVAILABLE,
            is_simulated=True,
        )
        self.mock_nav_service.plan_route.return_value = mock_route

        est = self.service.estimate_travel("Office", "Airport", TravelMode.DRIVING)
        self.assertIsNotNone(est)
        assert est is not None
        self.assertEqual(est.origin, "Office")
        self.assertEqual(est.destination, "Airport")
        self.assertEqual(est.distance_km, 25.0)
        self.assertEqual(est.duration_minutes, 30.0)
        self.assertTrue(est.is_simulated)
        self.assertIsNone(est.error)

    def test_estimate_travel_handles_routing_unavailable(self) -> None:
        self.mock_nav_service.plan_route.side_effect = RoutingNotAvailableError(
            "Offline map not installed"
        )
        est = self.service.estimate_travel("Office", "Airport")
        self.assertIsNotNone(est)
        assert est is not None
        self.assertIn("Offline routing unavailable", str(est.error))
        self.assertEqual(est.duration_minutes, 0.0)

    def test_estimate_travel_handles_destination_not_found(self) -> None:
        self.mock_nav_service.plan_route.side_effect = DestinationNotFoundError("Unknown venue")
        est = self.service.estimate_travel("Office", "Unknown venue")
        self.assertIsNotNone(est)
        assert est is not None
        self.assertIn("Unresolved location", str(est.error))

    def test_analyze_schedule_for_date_filters_and_analyzes(self) -> None:
        now = datetime.now().astimezone()
        today_iso_start = now.replace(hour=10, minute=0, second=0).isoformat()
        today_iso_end = now.replace(hour=11, minute=0, second=0).isoformat()

        # Task for today
        task_today = TaskItem(
            id="task_today",
            prompt="Dean Meeting at Admin Block",
            status="active",
            priority="high",
            metadata={
                "is_appointment": True,
                "start_time": today_iso_start,
                "end_time": today_iso_end,
                "location": "Admin Block",
            },
        )
        # Task for another month
        future_time = now + timedelta(days=60)
        task_future = TaskItem(
            id="task_future",
            prompt="Conference next month",
            status="active",
            priority="medium",
            metadata={
                "is_appointment": True,
                "start_time": future_time.isoformat(),
                "end_time": (future_time + timedelta(hours=2)).isoformat(),
            },
        )

        self.mock_task_mgr.list_tasks.return_value = [task_today, task_future]
        self.mock_nav_service.has_current_location.return_value = False

        result = self.service.analyze_schedule_for_date("today")
        self.assertEqual(result.entries_count, 1)
        self.assertEqual(result.entries[0].id, "task_today")

    def test_analyze_entries_direct(self) -> None:
        start = datetime(2026, 11, 5, 10, 0, tzinfo=timezone.utc)
        end = datetime(2026, 11, 5, 11, 0, tzinfo=timezone.utc)
        entry = ScheduleEntry(id="e1", title="Direct entry", start_time=start, end_time=end)

        result = self.service.analyze_entries([entry])
        self.assertEqual(result.entries_count, 1)
        self.assertEqual(len(result.conflicts), 0)


if __name__ == "__main__":
    unittest.main()
