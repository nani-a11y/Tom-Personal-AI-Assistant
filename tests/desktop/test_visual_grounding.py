"""Automated Unit and Live Wayland Tests for Desktop Visual Grounding (Stage 10.5).

Tests:
1. Coordinate conversions: display scaling, downsampling, and monitor offsets.
2. Screen capture authorization and fail-closed security.
3. Visual and accessibility tree correlation for buttons, text fields, and windows.
4. Natural language target resolution: "Save button", "search field", "browser window".
5. Ambiguity detection and fail-closed behavior on duplicate targets.
6. Target freshness and stale target detection (window movement, closure, defunct controls).
7. Sensitive field detection and redaction (password fields, credential names).
8. Missing accessibility tree handling (e.g. toolkit-accessibility disabled).
9. Live GNOME Wayland desktop visual grounding probe.
"""

from __future__ import annotations

import os
import unittest
from unittest.mock import MagicMock, patch

import pytest

from openjarvis.automation.permissions import (
    ActionType,
    HumanInteractiveToken,
    PermissionManager,
)
from openjarvis.desktop.discovery import DesktopDiscoveryService
from openjarvis.desktop.models import (
    AmbiguousGroundedTargetError,
    BoundingBox,
    GroundedTarget,
    GroundingResult,
    StaleTargetError,
    TargetNotFoundError,
    UIElementNode,
    VisualCaptureUnauthorizedError,
    VisualGroundingError,
    WindowInfo,
)
from openjarvis.desktop.visual_grounding import (
    DesktopVisualGroundingService,
    DisplayGeometry,
    ROLE_SYNONYMS,
)
from openjarvis.desktop.window_manager import DesktopWindowManager
from openjarvis.vision.processor import ImageProcessor, ProcessedImage
from openjarvis.vision.screen_capture import (
    CaptureResult,
    MockScreenCaptureBackend,
    ScreenCaptureService,
)
from tests.test_token_helper import create_test_token


class MockWindowTree:
    """Helper creating a deterministic mock window with controls for visual grounding tests."""

    @staticmethod
    def create_mock_window(
        app_name: str = "text_editor",
        window_name: str = "Editor - Document1",
        win_x: int = 100,
        win_y: int = 50,
        win_w: int = 800,
        win_h: int = 600,
        include_sensitive: bool = True,
        duplicate_buttons: bool = False,
    ) -> WindowInfo:
        win_box = BoundingBox(x=win_x, y=win_y, width=win_w, height=win_h)

        # Children controls
        save_btn = UIElementNode(
            name="Save",
            role="push_button",
            description="Save document",
            states=["VISIBLE", "SHOWING", "ENABLED"],
            extents=BoundingBox(x=win_x + 20, y=win_y + 40, width=80, height=30),
            actions=["click"],
            path="/0/0",
            depth=1,
        )

        search_entry = UIElementNode(
            name="Search",
            role="entry",
            description="Search document content",
            states=["VISIBLE", "SHOWING", "FOCUSED"],
            extents=BoundingBox(x=win_x + 120, y=win_y + 40, width=200, height=30),
            actions=["activate"],
            path="/0/1",
            depth=1,
        )

        cancel_btn1 = UIElementNode(
            name="Cancel",
            role="push_button",
            description="Cancel action",
            states=["VISIBLE", "SHOWING"],
            extents=BoundingBox(x=win_x + 350, y=win_y + 40, width=80, height=30),
            actions=["click"],
            path="/0/2",
            depth=1,
        )

        children = [save_btn, search_entry, cancel_btn1]

        if duplicate_buttons:
            cancel_btn2 = UIElementNode(
                name="Cancel",
                role="push_button",
                description="Secondary cancel button",
                states=["VISIBLE", "SHOWING"],
                extents=BoundingBox(x=win_x + 450, y=win_y + 40, width=80, height=30),
                actions=["click"],
                path="/0/3",
                depth=1,
            )
            children.append(cancel_btn2)

        if include_sensitive:
            pwd_field = UIElementNode(
                name="Password",
                role="password_text",
                description="Enter account password",
                states=["VISIBLE", "SHOWING", "PROTECTED"],
                extents=BoundingBox(x=win_x + 20, y=win_y + 100, width=200, height=30),
                actions=["activate"],
                path="/0/4",
                depth=1,
            )
            children.append(pwd_field)

        root = UIElementNode(
            name=window_name,
            role="frame",
            description="Top-level window frame",
            states=["VISIBLE", "ACTIVE", "SHOWING"],
            extents=win_box,
            actions=[],
            path="/0",
            depth=0,
            children=children,
        )

        return WindowInfo(
            app_name=app_name,
            window_name=window_name,
            role="frame",
            states=["VISIBLE", "ACTIVE", "SHOWING"],
            extents=win_box,
            actions=[],
            is_active=True,
            is_focused=True,
            inner_tree_available=True,
            root_element=root,
            element_count=len(children) + 1,
        )


class TestDisplayGeometry(unittest.TestCase):
    """Unit tests for coordinate conversions and display geometry."""

    def setUp(self) -> None:
        self.geom = DisplayGeometry(
            width=1366,
            height=768,
            scale_factor=1.0,
            offset_x=0,
            offset_y=0,
        )

    def test_screen_to_visual_scaling(self) -> None:
        """Verify logical screen coordinates map correctly to downsampled visual image pixels."""
        # Logical button at (100, 200, 80, 40)
        screen_box = BoundingBox(x=100, y=200, width=80, height=40)
        # Screenshot downsampled to 1024 x 576 (aspect ratio preserved)
        vis_box = self.geom.screen_to_visual(screen_box, screenshot_width=1024, screenshot_height=576)

        expected_x = int(round(100 * (1024 / 1366)))
        expected_y = int(round(200 * (576 / 768)))
        expected_w = int(round(80 * (1024 / 1366)))
        expected_h = int(round(40 * (576 / 768)))

        self.assertEqual(vis_box.x, expected_x)
        self.assertEqual(vis_box.y, expected_y)
        self.assertEqual(vis_box.width, expected_w)
        self.assertEqual(vis_box.height, expected_h)

    def test_visual_to_screen_roundtrip(self) -> None:
        """Verify visual pixel coordinates roundtrip back to logical screen coordinates."""
        orig_box = BoundingBox(x=200, y=300, width=100, height=50)
        vis_box = self.geom.screen_to_visual(orig_box, screenshot_width=1366, screenshot_height=768)
        screen_back = self.geom.visual_to_screen(vis_box, screenshot_width=1366, screenshot_height=768)

        self.assertEqual(screen_back.x, orig_box.x)
        self.assertEqual(screen_back.y, orig_box.y)
        self.assertEqual(screen_back.width, orig_box.width)
        self.assertEqual(screen_back.height, orig_box.height)

    def test_monitor_offset_translation(self) -> None:
        """Verify multi-monitor secondary display offset translation."""
        secondary_geom = DisplayGeometry(
            width=1920,
            height=1080,
            offset_x=1366,  # Positioned to the right of primary monitor
            offset_y=0,
        )
        # Button on secondary monitor at global screen X=1466 (relative X=100)
        screen_box = BoundingBox(x=1466, y=100, width=120, height=40)
        vis_box = secondary_geom.screen_to_visual(screen_box, screenshot_width=1920, screenshot_height=1080)

        self.assertEqual(vis_box.x, 100)
        self.assertEqual(vis_box.y, 100)
        self.assertEqual(vis_box.width, 120)
        self.assertEqual(vis_box.height, 40)


class TestVisualGroundingService(unittest.TestCase):
    """Unit tests for DesktopVisualGroundingService logic, correlation, and target resolution."""

    def setUp(self) -> None:
        self.perm_mgr = PermissionManager()
        self.approval_store = self.perm_mgr.approval_store
        self.mock_capture_backend = MockScreenCaptureBackend()
        self.capture_service = ScreenCaptureService(
            permission_manager=self.perm_mgr,
            backend=self.mock_capture_backend,
        )
        self.mock_window = MockWindowTree.create_mock_window(duplicate_buttons=False)

        # Mock discovery and window manager
        self.mock_discovery = MagicMock(spec=DesktopDiscoveryService)
        self.mock_discovery.inspect_window.return_value = self.mock_window
        self.mock_wm = MagicMock(spec=DesktopWindowManager)
        self.mock_wm.list_windows.return_value = [self.mock_window]

        self.service = DesktopVisualGroundingService(
            discovery_service=self.mock_discovery,
            window_manager=self.mock_wm,
            capture_service=self.capture_service,
            permission_manager=self.perm_mgr,
            geometry=DisplayGeometry(width=1366, height=768),
        )

    def tearDown(self) -> None:
        self.approval_store.close()

    # -------------------------------------------------------------------------
    # 1. Screen Capture Authorization Tests
    # -------------------------------------------------------------------------

    def test_capture_screen_unauthorized_fails_closed(self) -> None:
        """Verify capture_screen strictly raises VisualCaptureUnauthorizedError without token."""
        with self.assertRaises(VisualCaptureUnauthorizedError) as ctx:
            self.service.capture_screen(target="primary_screen")
        self.assertIn("unauthorized", str(ctx.exception).lower())

    def test_capture_screen_authorized_succeeds(self) -> None:
        """Verify capture_screen succeeds when provided with a valid authorization callback."""
        def _cb(prompt: str, action_id: str = "") -> HumanInteractiveToken:
            return create_test_token(
                self.perm_mgr,
                action_id=action_id,
                action_type=ActionType.SCREEN_CAPTURE,
                target="primary_screen",
            )

        res = self.service.capture_screen(confirm_callback=_cb, target="primary_screen")
        self.assertIsInstance(res, CaptureResult)
        self.assertEqual(res.target, "primary_screen")

    # -------------------------------------------------------------------------
    # 2. Desktop Grounding & Correlation Tests
    # -------------------------------------------------------------------------

    def test_ground_desktop_correlates_elements(self) -> None:
        """Verify ground_desktop retrieves windows and controls with screen and visual bounds."""
        # Create a mock screenshot result
        mock_img = ProcessedImage(
            base64_data="mock",
            format="PNG",
            width=1024,
            height=576,
            original_format="PNG",
            original_width=1366,
            original_height=768,
            size_bytes=1000,
            mime_type="image/png",
        )
        screenshot = CaptureResult(image=mock_img, target="screen", captured_at="now", source_backend="mock")

        targets = self.service.ground_desktop(screenshot=screenshot)
        self.assertGreater(len(targets), 0)

        # Check window frame target
        win_tgt = next((t for t in targets if t.role == "frame"), None)
        self.assertIsNotNone(win_tgt)
        self.assertEqual(win_tgt.window_name, "Editor - Document1")
        self.assertIsNotNone(win_tgt.screen_bounds)
        self.assertIsNotNone(win_tgt.visual_bounds)
        self.assertIn("screenshot_correlated", win_tgt.evidence)

        # Check button target
        btn_tgt = next((t for t in targets if t.name == "Save" and t.role == "push_button"), None)
        self.assertIsNotNone(btn_tgt)
        self.assertTrue(btn_tgt.is_safe)
        self.assertFalse(btn_tgt.needs_confirmation)

    def test_sensitive_field_protection_and_flagging(self) -> None:
        """Verify password controls are flagged as unsafe and requiring confirmation."""
        targets = self.service.ground_desktop()
        pwd_tgt = next((t for t in targets if t.name == "Password"), None)
        self.assertIsNotNone(pwd_tgt)
        self.assertFalse(pwd_tgt.is_safe, "Password field must be marked unsafe for direct automated input.")
        self.assertTrue(pwd_tgt.needs_confirmation, "Password field must require confirmation.")

    def test_missing_extents_handled_safely(self) -> None:
        """Verify controls without bounding boxes do not fabricate coordinates."""
        no_extents_node = UIElementNode(
            name="UnplacedLabel",
            role="label",
            description="",
            states=["VISIBLE"],
            extents=None,  # No extents available
            actions=[],
            path="/0/9",
            depth=1,
        )
        custom_win = MockWindowTree.create_mock_window()
        custom_win.root_element.children.append(no_extents_node)
        self.mock_discovery.inspect_window.return_value = custom_win

        targets = self.service.ground_desktop()
        unplaced = next((t for t in targets if t.name == "UnplacedLabel"), None)
        self.assertIsNotNone(unplaced)
        self.assertIsNone(unplaced.screen_bounds)
        self.assertIsNone(unplaced.visual_bounds)
        self.assertNotIn("atspi_element_extents", unplaced.evidence)

    # -------------------------------------------------------------------------
    # 3. Target Resolution Tests (Natural Language)
    # -------------------------------------------------------------------------

    def test_resolve_button_query(self) -> None:
        """Query 'Find the Save button' resolves to the Save push_button."""
        res = self.service.resolve_target("Find the Save button")
        self.assertFalse(res.is_ambiguous)
        self.assertIsNotNone(res.best_match)
        self.assertEqual(res.best_match.name, "Save")
        self.assertEqual(res.best_match.role, "push_button")
        self.assertGreater(res.best_match.confidence, 0.7)

    def test_resolve_search_field_query(self) -> None:
        """Query 'Where is the search field?' resolves to the Search entry."""
        res = self.service.resolve_target("Where is the search field?")
        self.assertFalse(res.is_ambiguous)
        self.assertIsNotNone(res.best_match)
        self.assertEqual(res.best_match.name, "Search")
        self.assertEqual(res.best_match.role, "entry")

    def test_resolve_browser_window_query(self) -> None:
        """Query 'Show me the editor window' resolves to the window frame."""
        res = self.service.resolve_target("Show me the editor window")
        self.assertFalse(res.is_ambiguous)
        self.assertIsNotNone(res.best_match)
        self.assertEqual(res.best_match.role, "frame")
        self.assertIn("Editor", res.best_match.window_name)

    def test_resolve_focused_text_field(self) -> None:
        """Query 'Find the currently focused text field' prioritizes focused controls."""
        res = self.service.resolve_target("Find the currently focused text field", focused_only=True)
        self.assertFalse(res.is_ambiguous)
        self.assertIsNotNone(res.best_match)
        self.assertEqual(res.best_match.name, "Search")
        self.assertIn("FOCUSED", res.best_match.states)

    def test_ambiguous_targets_fails_closed(self) -> None:
        """Verify query matching multiple identical controls returns is_ambiguous=True without guessing."""
        # Use window with duplicate Cancel buttons
        ambig_win = MockWindowTree.create_mock_window(duplicate_buttons=True)
        self.mock_discovery.inspect_window.return_value = ambig_win
        self.mock_wm.list_windows.return_value = [ambig_win]

        res = self.service.resolve_target("Cancel button")
        self.assertTrue(res.is_ambiguous)
        self.assertIsNone(res.best_match, "Must not guess a winner when duplicate candidates exist.")
        self.assertIsNotNone(res.ambiguity_reason)
        self.assertIn("Ambiguous", res.ambiguity_reason)
        self.assertGreaterEqual(len(res.candidates), 2)

    def test_target_not_found_returns_clean_result(self) -> None:
        """Query for a non-existent control returns zero candidates cleanly."""
        res = self.service.resolve_target("Submit Payment button")
        self.assertFalse(res.is_ambiguous)
        self.assertIsNone(res.best_match)
        self.assertEqual(len(res.candidates), 0)

    # -------------------------------------------------------------------------
    # 4. Target Freshness & Staleness Tests
    # -------------------------------------------------------------------------

    def test_target_freshness_verified_when_unmoved(self) -> None:
        """Verify verify_target_freshness returns True for unchanged control."""
        targets = self.service.ground_desktop()
        save_tgt = next(t for t in targets if t.name == "Save")
        self.assertTrue(self.service.verify_target_freshness(save_tgt))

    def test_stale_target_detected_when_window_closed(self) -> None:
        """Verify StaleTargetError raised when target application window closed."""
        targets = self.service.ground_desktop()
        save_tgt = next(t for t in targets if t.name == "Save")

        # Simulate window closed
        self.mock_wm.list_windows.return_value = []
        with self.assertRaises(StaleTargetError) as ctx:
            self.service.verify_target_freshness(save_tgt)
        self.assertIn("closed", str(ctx.exception).lower())

    def test_stale_target_detected_when_element_moved(self) -> None:
        """Verify StaleTargetError raised when target control shifted substantially."""
        targets = self.service.ground_desktop()
        save_tgt = next(t for t in targets if t.name == "Save")

        # Simulate button moved from x=120 to x=300
        moved_win = MockWindowTree.create_mock_window()
        save_node = next(c for c in moved_win.root_element.children if c.name == "Save")
        save_node.extents = BoundingBox(x=500, y=500, width=80, height=30)
        self.mock_discovery.inspect_window.return_value = moved_win

        with self.assertRaises(StaleTargetError) as ctx:
            self.service.verify_target_freshness(save_tgt, tolerance_px=20)
        self.assertIn("moved", str(ctx.exception).lower())

    def test_missing_inner_tree_handled_safely(self) -> None:
        """Verify window frame is grounded even when inner tree is unpopulated."""
        unpopulated_win = WindowInfo(
            app_name="chromium",
            window_name="Browser",
            role="frame",
            states=["VISIBLE", "ACTIVE"],
            extents=BoundingBox(x=0, y=0, width=1000, height=700),
            actions=[],
            inner_tree_available=False,
            limitation_note="Inner tree unpopulated.",
        )
        self.mock_wm.list_windows.return_value = [unpopulated_win]
        self.mock_discovery.inspect_window.return_value = unpopulated_win

        targets = self.service.ground_desktop()
        self.assertEqual(len(targets), 1)
        self.assertEqual(targets[0].role, "frame")


@pytest.mark.live
class TestLiveWaylandVisualGrounding(unittest.TestCase):
    """Empirical live test probing current desktop visual grounding under GNOME Wayland."""

    def test_live_desktop_grounding_probe(self) -> None:
        """Probe real running applications on GNOME Wayland without modifying state."""
        service = DesktopVisualGroundingService()
        geom = service.detect_display_geometry()
        self.assertGreater(geom.width, 0)
        self.assertGreater(geom.height, 0)

        # Ground running desktop windows
        targets = service.ground_desktop()
        self.assertIsInstance(targets, list)

        # Check if any window was grounded
        if targets:
            first = targets[0]
            self.assertIsInstance(first, GroundedTarget)
            self.assertTrue(len(first.app_name) > 0)
            self.assertIsInstance(first.evidence, list)


if __name__ == "__main__":
    unittest.main()
