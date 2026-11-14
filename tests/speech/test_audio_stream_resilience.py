"""Tests for Phase 13.5 Step 2: Audio Stream Device Resilience.

Verifies:
1. PipeWire/ALSA input disconnection detection.
2. Automatic recovery and reinitialization on device reconnect.
3. Input device change detection (e.g. plugging in USB microphone/headset).
4. Safe sample-rate adaptation and resampling when hardware rejects 16 kHz.
5. Stale audio buffer purging and prevention of duplicate streams or leaks.
6. Graceful failure and cooldown backoff when device recovery fails.
"""

from __future__ import annotations

import queue
import time
from unittest import mock
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from openjarvis.speech.audio_stream import (
    AudioStreamError,
    AudioStreamManager,
    MicrophoneError,
)


class TestAudioStreamDeviceResilience:
    """Test suite for device disconnection, device switching, and recovery."""

    def test_detects_inactive_stream_as_unhealthy(self) -> None:
        """When the underlying PortAudio stream becomes inactive, stream is marked unhealthy."""
        manager = AudioStreamManager()
        manager._recording_active.set()

        mock_stream = MagicMock()
        mock_stream.active = True
        manager._in_stream = mock_stream
        manager._last_device_info = {"name": "default_mic", "index": 0}

        with patch("sounddevice.query_devices", return_value={"name": "default_mic", "index": 0}):
            assert manager.is_stream_healthy() is True

            # Simulate stream termination
            mock_stream.active = False
            assert manager.is_stream_healthy() is False

    def test_finished_callback_flags_disconnection(self) -> None:
        """PortAudio finished_callback marks device disconnected when recording is active."""
        mock_sd = MagicMock()
        captured_callbacks = {}

        def mock_raw_input_stream(**kwargs):
            captured_callbacks["finished"] = kwargs.get("finished_callback")
            stream = MagicMock()
            stream.active = True
            return stream

        mock_sd.RawInputStream.side_effect = mock_raw_input_stream
        mock_sd.query_devices.return_value = {"name": "hw_mic", "index": 1}

        with patch.dict("sys.modules", {"sounddevice": mock_sd}):
            manager = AudioStreamManager()
            manager.start_recording()
            assert manager.is_stream_healthy() is True

            # Trigger PortAudio finished callback (unexpected termination)
            assert "finished" in captured_callbacks
            captured_callbacks["finished"]()

            assert manager._device_disconnected.is_set()
            assert manager.is_stream_healthy() is False

    def test_device_change_detected(self) -> None:
        """Switching default input device is detected by check_device_changed."""
        manager = AudioStreamManager()
        manager._recording_active.set()
        manager._in_stream = MagicMock(active=True)
        manager._last_device_info = {"name": "Builtin Mic", "index": 0}

        # Query returns new USB device
        with patch("sounddevice.query_devices", return_value={"name": "USB Headset Mic", "index": 2}):
            assert manager.check_device_changed() is True
            assert manager.is_stream_healthy() is False

    def test_automatic_recovery_on_read_chunk(self) -> None:
        """read_chunk triggers automatic stream recovery when stream is unhealthy."""
        mock_sd = MagicMock()
        old_stream = MagicMock()
        old_stream.active = False
        new_stream = MagicMock()
        new_stream.active = True

        mock_sd.RawInputStream.return_value = new_stream
        mock_sd.query_devices.return_value = {"name": "Recovered Mic", "index": 1}

        with patch.dict("sys.modules", {"sounddevice": mock_sd}):
            manager = AudioStreamManager()
            manager._recording_active.set()
            manager._in_stream = old_stream
            manager._device_disconnected.set()
            manager._last_recovery_attempt = 0.0

            # Queue is empty, stream is disconnected -> triggers recovery
            chunk = manager.read_chunk(timeout=0.01, auto_recover=True)
            assert chunk is None

            # Verify old stream was closed
            assert old_stream.close.called
            # Verify new stream was initialized and started
            assert mock_sd.RawInputStream.called
            assert new_stream.start.called
            assert not manager._device_disconnected.is_set()
            assert manager._consecutive_recovery_failures == 0

    def test_recovery_purges_stale_audio_buffers(self) -> None:
        """Stream recovery clears any stale audio packets accumulated prior to failure."""
        mock_sd = MagicMock()
        new_stream = MagicMock()
        new_stream.active = True
        mock_sd.RawInputStream.return_value = new_stream
        mock_sd.query_devices.return_value = {"name": "Clean Mic", "index": 0}

        with patch.dict("sys.modules", {"sounddevice": mock_sd}):
            manager = AudioStreamManager()
            manager._recording_active.set()
            manager._in_stream = MagicMock(active=False)
            manager._last_recovery_attempt = 0.0

            # Inject stale frames
            manager._recorded_frames.append(b"stale_audio_1")
            manager._audio_queue.put(b"stale_audio_2")

            assert len(manager._recorded_frames) == 1
            assert not manager._audio_queue.empty()

            recovered = manager.recover_input_stream()
            assert recovered is True

            # Stale buffers must be empty
            assert len(manager._recorded_frames) == 0
            assert manager._audio_queue.empty()

    def test_sample_rate_adaptation_and_resampling(self) -> None:
        """When hardware rejects 16 kHz and defaults to 48 kHz, manager resamples seamlessly."""
        # 1. Test resampling helper directly
        # 48 kHz mono 16-bit PCM (480 samples = 10ms) -> 16 kHz (160 samples = 10ms)
        orig_rate = 48000
        target_rate = 16000
        sine_48k = (np.sin(2 * np.pi * 440 * np.linspace(0, 0.01, 480)) * 30000).astype(np.int16).tobytes()

        resampled_16k = AudioStreamManager._resample_pcm16(sine_48k, orig_rate, target_rate)
        # Expected sample count: 160 samples * 2 bytes = 320 bytes
        assert len(resampled_16k) == 160 * 2

        # 2. Test manager fallback in start_recording
        mock_sd = MagicMock()
        # check_input_settings raises error for 16000
        mock_sd.check_input_settings.side_effect = RuntimeError("Invalid sample rate: 16000")
        mock_sd.query_devices.return_value = {"name": "48k Only Mic", "index": 3, "default_samplerate": 48000}
        mock_stream = MagicMock()
        mock_stream.active = True
        mock_sd.RawInputStream.return_value = mock_stream

        with patch.dict("sys.modules", {"sounddevice": mock_sd}):
            manager = AudioStreamManager(input_sample_rate=16000)
            manager.start_recording()

            # Verify RawInputStream was opened at native 48000 Hz
            _, kwargs = mock_sd.RawInputStream.call_args
            assert kwargs["samplerate"] == 48000
            assert manager._native_sample_rate == 48000

    def test_recovery_failure_and_cooldown_backoff(self) -> None:
        """When device is completely unavailable, recovery fails closed with backoff cooldown."""
        mock_sd = MagicMock()
        mock_sd.query_devices.side_effect = RuntimeError("No input devices found")

        with patch.dict("sys.modules", {"sounddevice": mock_sd}):
            manager = AudioStreamManager()
            manager._recording_active.set()
            manager._in_stream = MagicMock(active=False)
            manager._last_recovery_attempt = 0.0

            # First attempt fails
            recovered = manager.recover_input_stream()
            assert recovered is False
            assert manager._consecutive_recovery_failures == 1
            assert manager._device_disconnected.is_set()

            # Second attempt within cooldown is skipped
            skipped = manager.recover_input_stream()
            assert skipped is False
            # consecutive_recovery_failures should not increment because attempt was throttled
            assert manager._consecutive_recovery_failures == 1

    def test_concurrent_recovery_prevented(self) -> None:
        """Multiple concurrent callers cannot spawn duplicate streams during recovery."""
        mock_sd = MagicMock()
        new_stream = MagicMock()
        new_stream.active = True
        mock_sd.RawInputStream.return_value = new_stream
        mock_sd.query_devices.return_value = {"name": "Single Mic", "index": 0}

        with patch.dict("sys.modules", {"sounddevice": mock_sd}):
            manager = AudioStreamManager()
            manager._recording_active.set()
            manager._in_stream = MagicMock(active=False)
            manager._last_recovery_attempt = 0.0

            # Simulate recovery lock already held by another thread
            assert manager._recovery_lock.acquire(blocking=False)
            try:
                # Concurrent call should return False immediately
                assert manager.recover_input_stream() is False
            finally:
                manager._recovery_lock.release()
