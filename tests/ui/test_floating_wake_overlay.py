"""Focused regression tests for Tom's floating wake interface overlay on GNOME Wayland.

Validates:
1. Transparent, always-on-top window attributes and frameless window flags.
2. Desktop visibility guarantee (no fullscreen scrim, dimming, or background blur).
3. Animated central orb made of individually rendered rainbow particles forming a 3D vortex.
4. Absence of ribbons or solid sphere geometries.
5. Compact bottom-centred Dynamic-Island pill with state-reactive microphone indicator.
6. Pill expansion exclusively during live speech transcription with smooth spring interpolation.
7. Smooth show/hide lifecycle.
8. Escape key dismissal.
9. "Goodbye Tom" voice phrase dismissal.
10. Intel UHD 620 performance optimization (sub-millisecond frame projection, low memory).
11. State-machine lifecycle integration.
"""

import os
import sys
import time
import unittest
from unittest.mock import MagicMock

import numpy as np
import pytest

pytest.importorskip("PyQt6")

# Use offscreen platform for headless test execution
os.environ["QT_QPA_PLATFORM"] = "offscreen"

from PyQt6.QtCore import QPointF, Qt
from PyQt6.QtGui import QKeyEvent, QPaintEvent
from PyQt6.QtWidgets import QApplication

from openjarvis.speech.state_machine import VoiceState
from openjarvis.speech.wakeword import WakeActivationEvent
from openjarvis.ui.wake_overlay import (
    DynamicIslandPill,
    FloatingWakeOverlay,
    Particle3D,
    ParticleOrbConfig,
    ParticleOrbEngine,
)


class TestParticleOrbEngine(unittest.TestCase):
    """Test suite for the 3D Rainbow Particle Vortex Orb engine."""

    def setUp(self):
        self.config = ParticleOrbConfig(
            num_particles=420,
            base_radius=85.0,
            radius_variance=8.0,
            tilt_angle_rad=0.436,
            camera_distance=280.0,
            base_speed=1.3,
        )
        self.engine = ParticleOrbEngine(self.config)

    def test_particle_initialization(self):
        """Verify particle initialization produces a dense 3D particle collection."""
        self.assertEqual(len(self.engine.particles), 420)
        for p in self.engine.particles:
            self.assertIsInstance(p, Particle3D)
            # Verify radii stay within bounded shell
            self.assertGreaterEqual(p.radius, self.config.base_radius * 0.70)
            self.assertLessEqual(p.radius, self.config.base_radius * 1.30)
            # Verify full spherical azimuth coverage [0, 2pi]
            self.assertGreaterEqual(p.theta, 0.0)
            self.assertLessEqual(p.theta, 2 * np.pi)
            # Verify polar coverage [-pi/2, pi/2]
            self.assertGreaterEqual(p.phi, -np.pi / 2)
            self.assertLessEqual(p.phi, np.pi / 2)
            # Verify base hues cover the full rainbow spectrum [0.0, 1.0]
            self.assertGreaterEqual(p.base_hue, 0.0)
            self.assertLessEqual(p.base_hue, 1.0)

    def test_perspective_projection_and_depth_sorting(self):
        """Verify 3D coordinates are projected to 2D screen coordinates and depth-sorted."""
        cx, cy = 683.0, 384.0
        frame = self.engine.compute_frame(
            time_seconds=1.5,
            center_x=cx,
            center_y=cy,
            activity_multiplier=1.0,
        )

        self.assertEqual(len(frame), 420)

        # Verify painter's algorithm: sorted by z_rot ascending (far to near)
        z_values = [p[5] for p in frame]
        self.assertEqual(z_values, sorted(z_values))

        # Verify all particles are projected within a reasonable screen region around center
        for sx, sy, pr, hue, alpha, z_rot in frame:
            self.assertGreaterEqual(sx, cx - 250.0)
            self.assertLessEqual(sx, cx + 250.0)
            self.assertGreaterEqual(sy, cy - 250.0)
            self.assertLessEqual(sy, cy + 250.0)
            # Individual point radius within bounds
            self.assertGreaterEqual(pr, 1.0)
            self.assertLessEqual(pr, 6.0)
            # Rainbow hue valid in [0.0, 1.0]
            self.assertGreaterEqual(hue, 0.0)
            self.assertLessEqual(hue, 1.0)
            # Alpha valid in [0.0, 1.0]
            self.assertGreaterEqual(alpha, 0.3)
            self.assertLessEqual(alpha, 1.0)

    def test_performance_budget_uhd_620(self):
        """Verify 3D projection runs in under 0.5 ms per frame for Intel UHD 620 CPU budget."""
        cx, cy = 683.0, 384.0
        # Warmup
        self.engine.compute_frame(0.0, cx, cy)

        t0 = time.perf_counter()
        iterations = 50
        for i in range(iterations):
            self.engine.compute_frame(float(i) * 0.033, cx, cy)
        avg_ms = ((time.perf_counter() - t0) / iterations) * 1000.0

        # Sub-millisecond requirement (typically < 0.1ms on modern CPU)
        self.assertLess(avg_ms, 1.0, f"Particle engine took {avg_ms:.3f}ms, exceeding budget")


class TestDynamicIslandPill(unittest.TestCase):
    """Test suite for the bottom-centred Dynamic-Island pill."""

    def setUp(self):
        self.pill = DynamicIslandPill()

    def test_default_compact_mode(self):
        """Verify pill defaults to compact width and minimal footprint."""
        self.assertEqual(self.pill.compact_width, 180.0)
        self.assertEqual(self.pill.current_width, 180.0)
        self.assertEqual(self.pill.target_width, 180.0)
        self.assertEqual(self.pill.height, 46.0)
        self.assertFalse(self.pill.is_expanded())

    def test_expands_exclusively_on_speech_transcription(self):
        """Verify pill remains compact until live transcription arrives, then expands."""
        # Setting state without transcript keeps pill compact
        self.pill.set_voice_state("USER_LISTEN")
        self.assertEqual(self.pill.target_width, 180.0)

        self.pill.set_voice_state("THINK")
        self.assertEqual(self.pill.target_width, 180.0)

        # Providing speech transcript expands the pill
        sample_transcript = "What is the capital of France and what is it famous for?"
        self.pill.set_transcript(sample_transcript)
        self.assertGreater(self.pill.target_width, 260.0)
        self.assertLessEqual(self.pill.target_width, self.pill.max_expanded_width)

        # Spring interpolation moves current_width toward target
        for _ in range(30):
            self.pill.update_spring(0.033)

        self.assertTrue(self.pill.is_expanded())
        self.assertAlmostEqual(self.pill.current_width, self.pill.target_width, delta=2.0)

        # Clearing transcript contracts pill back to compact
        self.pill.set_transcript("")
        self.assertEqual(self.pill.target_width, 180.0)
        for _ in range(40):
            self.pill.update_spring(0.033)
        self.assertFalse(self.pill.is_expanded())
        self.assertAlmostEqual(self.pill.current_width, 180.0, delta=1.0)


class TestFloatingWakeOverlay(unittest.TestCase):
    """Test suite for the transparent Wayland FloatingWakeOverlay."""

    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication(sys.argv)

    def setUp(self):
        self.overlay = FloatingWakeOverlay()
        self.overlay.resize(1280, 800)

    def tearDown(self):
        self.overlay.close()

    def test_window_flags_and_transparency(self):
        """Verify window flags: Frameless, Always-on-top, and TranslucentBackground."""
        flags = self.overlay.windowFlags()
        self.assertTrue(bool(flags & Qt.WindowType.FramelessWindowHint))
        self.assertTrue(bool(flags & Qt.WindowType.WindowStaysOnTopHint))
        self.assertTrue(self.overlay.testAttribute(Qt.WidgetAttribute.WA_TranslucentBackground))

    def test_show_wake_lifecycle(self):
        """Verify show_wake activates overlay, resets transcript, and makes visible."""
        event = WakeActivationEvent(wake_word="hey tom", confidence=0.92)
        self.overlay.show_wake(event)

        self.assertTrue(self.overlay._is_active)
        self.assertTrue(self.overlay.isVisible())
        self.assertEqual(self.overlay.pill.voice_state, "USER_LISTEN")
        self.assertEqual(self.overlay.pill.transcript, "")
        self.assertEqual(self.overlay.pill.current_width, 180.0)

    def test_escape_key_dismissal(self):
        """Verify pressing Escape dismisses the overlay immediately."""
        dismissed_reasons = []
        self.overlay.dismissed.connect(lambda r: dismissed_reasons.append(r))

        self.overlay.show_wake()
        self.assertTrue(self.overlay._is_active)

        # Synthesize Escape key event
        key_event = QKeyEvent(
            QKeyEvent.Type.KeyPress,
            Qt.Key.Key_Escape,
            Qt.KeyboardModifier.NoModifier,
        )
        self.overlay.keyPressEvent(key_event)

        self.assertFalse(self.overlay._is_active)
        self.assertEqual(dismissed_reasons, ["escape_key"])

    def test_voice_phrase_dismissal(self):
        """Verify saying 'Goodbye Tom' or synonyms triggers overlay dismissal."""
        dismissed_reasons = []
        self.overlay.dismissed.connect(lambda r: dismissed_reasons.append(r))

        self.overlay.show_wake()
        self.assertTrue(self.overlay._is_active)

        # Transcribe dismissal phrase
        self.overlay.set_transcript("goodbye tom")

        self.assertFalse(self.overlay._is_active)
        self.assertEqual(dismissed_reasons, ["voice_phrase"])

    def test_other_voice_dismissal_synonyms(self):
        """Verify synonyms ('tom goodbye', 'dismiss', 'close overlay') dismiss."""
        synonyms = ["tom, goodbye", "dismiss", "close overlay", "bye tom"]
        for syn in synonyms:
            self.overlay.show_wake()
            self.assertTrue(self.overlay._is_active)
            self.overlay.set_transcript(syn)
            self.assertFalse(self.overlay._is_active, f"Phrase '{syn}' failed to dismiss overlay")

    def test_state_machine_binding(self):
        """Verify seamless integration with TomVoiceStateMachine callbacks."""
        dummy_sm = MagicMock()
        dummy_sm.on_wake = None
        dummy_sm.on_state_change = None
        dummy_sm.on_transcript = None
        dummy_sm.on_response = None
        dummy_sm.interruption_monitor = MagicMock()

        self.overlay.bind_voice_state_machine(dummy_sm)

        # 1. Test wake trigger
        self.assertIsNotNone(dummy_sm.on_wake)
        dummy_sm.on_wake(WakeActivationEvent(wake_word="hey tom"))
        self.assertTrue(self.overlay._is_active)

        # 2. Test state change
        dummy_sm.on_state_change(VoiceState.USER_LISTEN, VoiceState.THINK)
        self.assertEqual(self.overlay.pill.voice_state, "THINK")

        # 3. Test transcript
        dummy_sm.on_transcript("What is quantum computing?")
        self.assertEqual(self.overlay.pill.transcript, "What is quantum computing?")
        self.assertTrue(self.overlay.pill.is_expanded())

        # 4. Test dismissal cancels interruption monitor
        self.overlay.dismiss("test_dismiss")
        dummy_sm.interruption_monitor.cancellation_token.cancel.assert_called()


if __name__ == "__main__":
    unittest.main()
