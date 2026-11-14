"""Floating wake interface for Tom on GNOME Wayland.

Provides a lightweight, transparent, always-on-top overlay featuring:
1. Animated central orb made from individually rendered rainbow particles (dense 3D particle vortex).
2. Compact bottom-centred Dynamic-Island-style pill with state-reactive microphone indicator.
3. Smooth spring-based pill expansion exclusively for live speech transcription.
4. Smooth show/hide lifecycle, Escape key dismissal, and voice dismissal ("Goodbye Tom").
5. Optimized for Intel UHD 620 integrated graphics and 8 GB RAM (pure QPainter, sub-millisecond per frame, zero cloud rendering).
"""

from __future__ import annotations

from dataclasses import dataclass, field
import logging
import math
import re
import sys
import time
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

import numpy as np

try:
    from PyQt6.QtCore import (
        QPointF,
        QRectF,
        Qt,
        QTimer,
        QVariantAnimation,
        pyqtSignal,
    )
    from PyQt6.QtGui import (
        QColor,
        QFont,
        QFontMetrics,
        QKeyEvent,
        QPainter,
        QPaintEvent,
        QPen,
    )
    from PyQt6.QtWidgets import QApplication, QWidget
    HAS_PYQT6 = True
except ImportError:
    HAS_PYQT6 = False

from openjarvis.speech.wakeword import WakeActivationEvent

logger = logging.getLogger(__name__)

# Dismissal voice command patterns
DISMISSAL_PATTERNS = [
    r"\bgoodbye\s+tom\b",
    r"\bgoodbye\b",
    r"\bbye\s+tom\b",
    r"\btom[,\s]+goodbye\b",
    r"\btom[,\s]+dismiss\b",
    r"\bdismiss\b",
    r"\bclose\s+overlay\b",
    r"\bhide\s+overlay\b",
]


@dataclass
class ParticleOrbConfig:
    """Configuration for the 3D Rainbow Particle Vortex Orb."""

    num_particles: int = 420
    base_radius: float = 85.0
    radius_variance: float = 8.0
    tilt_angle_rad: float = 0.436  # ~25 degrees perspective tilt
    camera_distance: float = 280.0
    base_speed: float = 1.3
    hue_cycle_speed: float = 0.08
    min_point_radius: float = 1.8
    max_point_radius: float = 3.6
    fps: int = 30


@dataclass
class Particle3D:
    """Internal state for a single 3D vortex particle."""

    radius: float
    theta: float
    phi: float
    speed: float
    size: float
    base_hue: float
    phase_offset: float


class ParticleOrbEngine:
    """Simulates a dense, spherical 3D particle vortex purely in NumPy/math."""

    def __init__(self, config: Optional[ParticleOrbConfig] = None) -> None:
        self.config = config or ParticleOrbConfig()
        self.particles: List[Particle3D] = []
        self._init_particles()

    def _init_particles(self) -> None:
        """Pre-allocate all particles with randomized spherical vortex coordinates."""
        cfg = self.config
        np.random.seed(42)  # Deterministic seed for pleasing initial dispersion
        radii = np.random.normal(cfg.base_radius, cfg.radius_variance, cfg.num_particles)
        radii = np.clip(radii, cfg.base_radius * 0.75, cfg.base_radius * 1.25)
        thetas = np.random.uniform(0, 2 * np.pi, cfg.num_particles)
        phis = np.random.uniform(-np.pi * 0.45, np.pi * 0.45, cfg.num_particles)
        speeds = np.random.uniform(cfg.base_speed * 0.7, cfg.base_speed * 1.3, cfg.num_particles)
        sizes = np.random.uniform(cfg.min_point_radius, cfg.max_point_radius, cfg.num_particles)
        hues = np.linspace(0.0, 1.0, cfg.num_particles, endpoint=False)
        phases = np.random.uniform(0, 2 * np.pi, cfg.num_particles)

        self.particles = [
            Particle3D(
                radius=float(radii[i]),
                theta=float(thetas[i]),
                phi=float(phis[i]),
                speed=float(speeds[i]),
                size=float(sizes[i]),
                base_hue=float(hues[i]),
                phase_offset=float(phases[i]),
            )
            for i in range(cfg.num_particles)
        ]
        self._radii = radii.copy()
        self._thetas = thetas.copy()
        self._phis = phis.copy()
        self._speeds = speeds.copy()
        self._sizes = sizes.copy()
        self._hues = hues.copy()
        self._phases = phases.copy()

    def compute_frame(
        self,
        time_seconds: float,
        center_x: float,
        center_y: float,
        activity_multiplier: float = 1.0,
    ) -> List[Tuple[float, float, float, float, float, float]]:
        """Compute projected 2D coordinates and visual properties for all particles.

        Returns:
            List of (screen_x, screen_y, projected_radius, hue, alpha, z_norm) sorted by depth.
        """
        cfg = self.config
        tilt = cfg.tilt_angle_rad
        cos_tilt = math.cos(tilt)
        sin_tilt = math.sin(tilt)
        d = cfg.camera_distance

        # Breathing pulsation based on activity
        pulse = 1.0 + 0.05 * math.sin(3.5 * time_seconds) * activity_multiplier

        # Vortex swirl dynamics
        current_theta = self._thetas + self._speeds * (time_seconds * activity_multiplier)
        current_phi = self._phis + 0.12 * np.sin(1.5 * time_seconds + self._phases)

        # 3D coordinates on pulsating sphere
        r_eff = self._radii * pulse
        cos_phi = np.cos(current_phi)
        x = r_eff * cos_phi * np.sin(current_theta)
        y = r_eff * np.sin(current_phi)
        z = r_eff * cos_phi * np.cos(current_theta)

        # 3D Tilt rotation around X axis
        y_rot = y * cos_tilt - z * sin_tilt
        z_rot = y * sin_tilt + z * cos_tilt

        # Perspective 3D projection
        scale = d / (d + z_rot)
        screen_x = center_x + x * scale
        screen_y = center_y + y_rot * scale
        proj_size = self._sizes * scale

        # Depth factor and rainbow hue
        z_norm = np.clip((z_rot + cfg.base_radius) / (2.0 * cfg.base_radius), 0.0, 1.0)
        alpha = 0.35 + 0.65 * z_norm
        hue = (self._hues + cfg.hue_cycle_speed * time_seconds) % 1.0

        # Sort back-to-front (ascending z_rot) for proper depth blending
        order = np.argsort(z_rot)

        return [
            (
                float(screen_x[idx]),
                float(screen_y[idx]),
                float(proj_size[idx]),
                float(hue[idx]),
                float(alpha[idx]),
                float(z_rot[idx]),
            )
            for idx in order
        ]


class DynamicIslandPill:
    """Encapsulates the geometry, spring animation, and state of the bottom-centred pill."""

    def __init__(self) -> None:
        self.compact_width: float = 180.0
        self.max_expanded_width: float = 540.0
        self.current_width: float = 180.0
        self.target_width: float = 180.0
        self.height: float = 46.0
        self.corner_radius: float = 23.0

        # Voice state and content
        self.voice_state: str = "WAKE_LISTEN"
        self.transcript: str = ""
        self.response_text: str = ""

        # Colors
        self.bg_color = QColor(16, 16, 22, 230)
        self.border_pen = QPen(QColor(255, 255, 255, 36), 1.2)

    def set_voice_state(self, state: str) -> None:
        """Update active voice state and adjust pill dimensions accordingly."""
        self.voice_state = str(state).upper()
        if not self.transcript:
            self.target_width = self.compact_width

    def set_transcript(self, text: str) -> None:
        """Set live speech transcript, expanding the pill smoothly."""
        self.transcript = text.strip()
        if self.transcript:
            # Approximate expanded width based on character count
            needed_w = min(self.max_expanded_width, max(260.0, 60.0 + len(self.transcript) * 8.5))
            self.target_width = needed_w
        else:
            self.target_width = self.compact_width

    def set_response(self, text: str) -> None:
        """Set final or intermediate response text."""
        self.response_text = text.strip()

    def update_spring(self, dt: float = 0.033) -> None:
        """Smoothly interpolate current width toward target width."""
        stiffness = 8.0
        self.current_width += (self.target_width - self.current_width) * min(1.0, stiffness * dt)

    def is_expanded(self) -> bool:
        """Return True if the pill is target-expanded or currently animating expanded for speech transcription."""
        return bool(
            self.transcript
            and (self.target_width > self.compact_width + 10.0 or self.current_width > self.compact_width + 10.0)
        )


if HAS_PYQT6:
    class FloatingWakeOverlay(QWidget):
        """Always-on-top transparent Wayland overlay triggered by wake-word activation."""

        dismissed = pyqtSignal(str)
        sig_wake = pyqtSignal(object)
        sig_state_change = pyqtSignal(str)
        sig_transcript = pyqtSignal(str)
        sig_response = pyqtSignal(str)
        sig_dismiss = pyqtSignal(str)

        def __init__(
            self,
            orb_config: Optional[ParticleOrbConfig] = None,
            parent: Optional[QWidget] = None,
        ) -> None:
            super().__init__(parent)
            self.orb_engine = ParticleOrbEngine(orb_config)
            self.pill = DynamicIslandPill()

            # Cross-thread signal connections
            self.sig_wake.connect(self.show_wake)
            self.sig_state_change.connect(self.set_voice_state)
            self.sig_transcript.connect(self.set_transcript)
            self.sig_response.connect(self.set_response)
            self.sig_dismiss.connect(self.dismiss)

            # Audio-reactive state tracking
            self._voice_state_machine: Optional[Any] = None
            self._audio_manager: Optional[Any] = None
            self._audio_level: float = 0.0

            # Window configuration: transparent, frameless, always-on-top
            self.setWindowFlags(
                Qt.WindowType.FramelessWindowHint
                | Qt.WindowType.WindowStaysOnTopHint
                | Qt.WindowType.Tool
            )
            self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
            self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating, False)
            self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)

            # Geometry setup
            self._init_geometry()

            # Render loop timer (30 FPS default for Intel UHD 620 optimization)
            self._timer = QTimer(self)
            self._timer.setInterval(int(1000 / self.orb_engine.config.fps))
            self._timer.timeout.connect(self._on_tick)

            # Smooth fade animation
            self._fade_anim = QVariantAnimation(self)
            self._fade_anim.setDuration(220)
            self._fade_anim.valueChanged.connect(self._on_fade_value)

            self._start_time: float = time.monotonic()
            self._current_opacity: float = 1.0
            self._is_active: bool = False
            self.on_dismiss: Optional[Callable[[str], None]] = None

        def _init_geometry(self) -> None:
            """Position overlay across active screen maintaining full transparency."""
            app = QApplication.instance()
            screen = app.primaryScreen() if app else None
            if screen:
                geo = screen.geometry()
                self.setGeometry(geo)
            else:
                self.resize(1280, 800)

        def _on_tick(self) -> None:
            """Timer tick: updates particle dynamics and triggers repaint."""
            self.pill.update_spring(0.033)
            # Sample live audio playback level for TTS reactivity
            if self._audio_manager is not None:
                raw_level = getattr(self._audio_manager, "get_output_level", lambda: 0.0)()
                if raw_level > self._audio_level:
                    self._audio_level = self._audio_level * 0.25 + raw_level * 0.75
                else:
                    self._audio_level = self._audio_level * 0.82 + raw_level * 0.18
            else:
                self._audio_level = 0.0
            self.update()

        def _on_fade_value(self, val: Any) -> None:
            """Update opacity during fade transitions."""
            self._current_opacity = float(val)
            self.update()
            if self._current_opacity <= 0.01:
                super().hide()
                self._timer.stop()

        def show_wake(self, event: Optional[WakeActivationEvent] = None) -> None:
            """Activate and smoothly display the overlay."""
            self._is_active = True
            self.pill.set_voice_state("USER_LISTEN")
            self.pill.set_transcript("")
            self.pill.current_width = self.pill.compact_width
            self.pill.target_width = self.pill.compact_width

            self._fade_anim.stop()
            self._fade_anim.setStartValue(self._current_opacity)
            self._fade_anim.setEndValue(1.0)

            self.show()
            self.raise_()
            self.activateWindow()
            self.setFocus()
            self._timer.start()
            self._fade_anim.start()

        def dismiss(self, reason: str = "user_dismiss") -> None:
            """Smoothly fade out and dismiss the overlay."""
            if not self._is_active and not self.isVisible():
                return
            self._is_active = False
            logger.info("Dismissing floating wake overlay: reason=%s", reason)

            self._fade_anim.stop()
            self._fade_anim.setStartValue(self._current_opacity)
            self._fade_anim.setEndValue(0.0)
            self._fade_anim.start()

            if self.on_dismiss is not None:
                try:
                    self.on_dismiss(reason)
                except Exception as exc:
                    logger.debug("Error in on_dismiss callback: %s", exc)

            self.dismissed.emit(reason)

        def keyPressEvent(self, event: QKeyEvent) -> None:
            """Handle keyboard shortcuts for dismissal (Escape)."""
            if event.key() == Qt.Key.Key_Escape:
                event.accept()
                self.dismiss(reason="escape_key")
                return
            super().keyPressEvent(event)

        def set_voice_state(self, state: Any) -> None:
            """Notify overlay of assistant state change."""
            state_str = getattr(state, "value", str(state)).upper()
            self.pill.set_voice_state(state_str)
            if state_str == "STOPPED":
                self.dismiss(reason="state_stopped")
            elif state_str == "WAKE_LISTEN" and self._is_active:
                self.dismiss(reason="standby")

        def set_transcript(self, text: str) -> None:
            """Display live transcription in the expanded pill and check dismissal voice commands."""
            if not text:
                return

            tx_clean = text.lower().strip()
            # Check for voice dismissal patterns ("Goodbye Tom", "dismiss", etc.)
            for pattern in DISMISSAL_PATTERNS:
                if re.search(pattern, tx_clean):
                    self.dismiss(reason="voice_phrase")
                    return

            self.pill.set_transcript(text)

        def set_response(self, text: str) -> None:
            """Update response text feedback."""
            self.pill.set_response(text)

        def bind_voice_state_machine(self, sm: Any) -> None:
            """Bind seamlessly to continuous voice state machine lifecycle."""
            self._voice_state_machine = sm
            if hasattr(sm, "audio_manager"):
                self._audio_manager = sm.audio_manager

            # Chain wake signal
            prev_wake = sm.on_wake
            def _wake_cb(ev: Any) -> None:
                self.sig_wake.emit(ev)
                if prev_wake:
                    prev_wake(ev)
            sm.on_wake = _wake_cb

            # Chain state changes
            prev_state_change = sm.on_state_change
            def _state_cb(old_s: Any, new_s: Any) -> None:
                new_str = getattr(new_s, "value", str(new_s))
                self.sig_state_change.emit(new_str)
                if prev_state_change:
                    prev_state_change(old_s, new_s)
            sm.on_state_change = _state_cb

            # Chain live transcription
            prev_tx = sm.on_transcript
            def _tx_cb(tx: str) -> None:
                self.sig_transcript.emit(tx)
                if prev_tx:
                    prev_tx(tx)
            sm.on_transcript = _tx_cb

            # Chain response output
            prev_resp = sm.on_response
            def _resp_cb(resp: str) -> None:
                self.sig_response.emit(resp)
                if prev_resp:
                    prev_resp(resp)
            sm.on_response = _resp_cb

            # Dismissal hook triggers immediate interruption and resets to standby
            def _dismiss_cb(reason: str) -> None:
                if hasattr(sm, "interrupt") and callable(getattr(sm, "interrupt")):
                    try:
                        sm.interrupt(reason=f"overlay_{reason}")
                    except Exception:
                        pass
                if hasattr(sm, "interruption_monitor") and sm.interruption_monitor:
                    if hasattr(sm.interruption_monitor, "cancellation_token"):
                        try:
                            sm.interruption_monitor.cancellation_token.cancel(f"Overlay dismissed: {reason}")
                        except Exception:
                            pass
                if hasattr(sm, "audio_manager") and sm.audio_manager:
                    try:
                        sm.audio_manager.stop_playback()
                        sm.audio_manager.clear_recording()
                    except Exception:
                        pass
                if hasattr(sm, "state") and getattr(sm.state, "value", str(sm.state)) not in ("WAKE_LISTEN", "STOPPED"):
                    if hasattr(sm, "_set_state"):
                        from openjarvis.speech.state_machine import VoiceState
                        sm._set_state(VoiceState.WAKE_LISTEN)
            self.on_dismiss = _dismiss_cb

        def paintEvent(self, event: QPaintEvent) -> None:
            """Paint central 3D rainbow particle orb and bottom Dynamic-Island pill."""
            painter = QPainter(self)
            painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
            painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)

            # 1. Desktop remains visible: explicitly transparent background (NO dimming, NO blur scrim)
            painter.setCompositionMode(QPainter.CompositionMode.CompositionMode_Source)
            painter.fillRect(self.rect(), QColor(0, 0, 0, 0))
            painter.setCompositionMode(QPainter.CompositionMode.CompositionMode_SourceOver)

            w = float(self.width())
            h = float(self.height())
            center_x = w / 2.0
            # Place central orb slightly above center for optimal visual balance
            orb_y = h * 0.46

            elapsed = time.monotonic() - self._start_time

            # State-reactive animation activity
            act_mult = 1.0
            if self.pill.voice_state == "THINK":
                act_mult = 1.8  # Energetic swirling during cognition
            elif self.pill.voice_state == "SPEAK":
                # Actively driven by Tom's actual TTS playback audio level!
                act_mult = 1.0 + 2.2 * self._audio_level
            elif self.pill.voice_state == "USER_LISTEN":
                act_mult = 1.15

            # 2. Render 3D Rainbow Particle Vortex Orb
            projected = self.orb_engine.compute_frame(
                time_seconds=elapsed,
                center_x=center_x,
                center_y=orb_y,
                activity_multiplier=act_mult,
            )

            fade = max(0.0, min(1.0, self._current_opacity))
            painter.setPen(Qt.PenStyle.NoPen)
            for sx, sy, pr, hue, alpha, z_rot in projected:
                # Dynamic rainbow coloring modulated by smooth fade opacity
                eff_alpha = alpha * fade
                color = QColor.fromHsvF(hue, 0.90, 1.0, eff_alpha)
                painter.setBrush(color)
                painter.drawEllipse(QPointF(sx, sy), pr, pr)

                # Soft glowing aura for front-most vortex particles
                if alpha > 0.8:
                    glow_color = QColor.fromHsvF(hue, 0.70, 1.0, eff_alpha * 0.22)
                    painter.setBrush(glow_color)
                    painter.drawEllipse(QPointF(sx, sy), pr * 2.0, pr * 2.0)

            # 3. Render Compact / Expanded Dynamic-Island Pill
            pill_w = self.pill.current_width
            pill_h = self.pill.height
            pill_x = center_x - (pill_w / 2.0)
            pill_y = h - 90.0

            pill_rect = QRectF(pill_x, pill_y, pill_w, pill_h)

            # Pill dark glass background and border modulated by fade opacity
            bg = QColor(16, 16, 22, int(230 * fade))
            border = QPen(QColor(255, 255, 255, int(36 * fade)), 1.2)
            painter.setPen(border)
            painter.setBrush(bg)
            painter.drawRoundedRect(pill_rect, self.pill.corner_radius, self.pill.corner_radius)

            # State-reactive microphone indicator (left badge)
            mic_cx = pill_x + 24.0
            mic_cy = pill_y + (pill_h / 2.0)

            mic_pulse = 1.0 + 0.15 * math.sin(4.0 * elapsed)
            mic_r = 11.0 * mic_pulse

            # Microphone badge color depends on assistant state
            if self.pill.voice_state in ("USER_LISTEN", "WAKE_LISTEN"):
                mic_color = QColor(16, 185, 129, int(230 * fade))  # Emerald green
                mic_glow = QColor(16, 185, 129, int(60 * fade))
            elif self.pill.voice_state == "THINK":
                mic_color = QColor(245, 158, 11, int(230 * fade))  # Amber
                mic_glow = QColor(245, 158, 11, int(60 * fade))
            elif self.pill.voice_state == "SPEAK":
                mic_color = QColor(139, 92, 246, int(230 * fade))  # Purple
                mic_glow = QColor(139, 92, 246, int(60 * fade))
            else:
                mic_color = QColor(156, 163, 175, int(200 * fade))
                mic_glow = QColor(156, 163, 175, int(40 * fade))

            # Outer glow ring
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(mic_glow)
            painter.drawEllipse(QPointF(mic_cx, mic_cy), mic_r * 1.5, mic_r * 1.5)

            # Inner microphone dot
            painter.setBrush(mic_color)
            painter.drawEllipse(QPointF(mic_cx, mic_cy), 5.5, 5.5)

            # Text rendering
            font = QFont("Cantarell", 11)
            font.setBold(False)
            painter.setFont(font)
            fm = QFontMetrics(font)

            text_x = pill_x + 44.0
            max_text_w = pill_w - 56.0
            text_rect = QRectF(text_x, pill_y, max_text_w, pill_h)

            if self.pill.is_expanded():
                # Display speech transcript
                painter.setPen(QColor(249, 250, 251, int(255 * fade)))
                elided = fm.elidedText(self.pill.transcript, Qt.TextElideMode.ElideRight, int(max_text_w))
                painter.drawText(text_rect, Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft, elided)
            else:
                # Display minimal status
                status_text = "Listening…" if self.pill.voice_state == "USER_LISTEN" else "Tom"
                if self.pill.voice_state == "THINK":
                    status_text = "Thinking…"
                elif self.pill.voice_state == "SPEAK":
                    status_text = "Speaking…"

                painter.setPen(QColor(209, 213, 219, int(240 * fade)))
                painter.drawText(text_rect, Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft, status_text)

            painter.end()

else:
    # Fallback stub for environments where PyQt6 is not present
    class FloatingWakeOverlay:  # type: ignore
        def __init__(self, *args, **kwargs):
            raise RuntimeError("PyQt6 is required for FloatingWakeOverlay.")


def launch_wake_overlay(duration_seconds: Optional[float] = None) -> None:
    """Launch the floating wake interface overlay in standalone mode."""
    if not HAS_PYQT6:
        raise RuntimeError("PyQt6 is required to run the floating wake interface.")

    app = QApplication.instance() or QApplication(sys.argv)
    overlay = FloatingWakeOverlay()
    overlay.show_wake()
    overlay.dismissed.connect(lambda _: app.quit())

    if duration_seconds is not None:
        QTimer.singleShot(int(duration_seconds * 1000), overlay.dismiss)

    sys.exit(app.exec())


if __name__ == "__main__":
    launch_wake_overlay()
