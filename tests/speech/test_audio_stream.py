"""Unit and integration tests for Tom's Non-Blocking AudioStreamManager."""

from __future__ import annotations

import io
import time
import unittest
import wave
import numpy as np
import pytest

from openjarvis.speech.audio_stream import (
    AudioStreamError,
    AudioStreamManager,
    MicrophoneError,
    PlaybackError,
    DEFAULT_INPUT_SAMPLE_RATE,
    DEFAULT_OUTPUT_SAMPLE_RATE,
    parse_audio_data,
)


class TestAudioStreamManager(unittest.TestCase):
    """Test suite for Phase 2 Step 1 non-blocking audio foundation."""

    def test_audio_data_parser_numpy(self):
        """parse_audio_data must preserve numpy arrays and sample rates."""
        arr = np.zeros(2400, dtype=np.float32)
        data, sr = parse_audio_data(arr, default_sample_rate=24000)
        self.assertEqual(data.shape, (2400,))
        self.assertEqual(sr, 24000)

    def test_audio_data_parser_wav_bytes(self):
        """parse_audio_data must correctly extract rate and data from WAV bytes."""
        sr = 24000
        buf = io.BytesIO()
        with wave.open(buf, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sr)
            wf.writeframes(np.zeros(2400, dtype=np.int16).tobytes())
        wav_bytes = buf.getvalue()

        data, extracted_sr = parse_audio_data(wav_bytes)
        self.assertEqual(extracted_sr, 24000)
        self.assertEqual(len(data), 2400)

    def test_lifecycle_and_context_manager(self):
        """AudioStreamManager must support clean start(), stop(), close() and context manager."""
        with AudioStreamManager() as manager:
            self.assertFalse(manager.is_recording())
            self.assertFalse(manager.is_playing())
            manager.start()
            self.assertTrue(manager.is_recording())
            time.sleep(0.05)
            manager.stop()
            self.assertFalse(manager.is_recording())

        # After close, starting again should raise AudioStreamError
        with self.assertRaises(AudioStreamError):
            manager.start()

    def test_microphone_recording_and_wav_generation(self):
        """Microphone capture must yield chunks and format them into valid WAV bytes."""
        manager = AudioStreamManager(input_sample_rate=16000)
        try:
            manager.start_recording()
            self.assertTrue(manager.is_recording())

            # Read at least one chunk within 0.5s
            chunk = manager.read_chunk(timeout=0.5)
            self.assertIsNotNone(chunk, "Expected audio chunk from microphone")
            self.assertGreater(len(chunk), 0)

            # Generate recorded WAV
            wav_bytes = manager.get_recorded_wav(clear=False)
            self.assertGreater(len(wav_bytes), 44)  # Valid WAV header is 44 bytes

            # Verify WAV header
            with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
                self.assertEqual(wf.getframerate(), 16000)
                self.assertEqual(wf.getnchannels(), 1)
                self.assertEqual(wf.getsampwidth(), 2)
        finally:
            manager.close()

    def test_non_blocking_playback_and_interruption(self):
        """play() must be non-blocking and stop_playback() must halt in < 60ms."""
        manager = AudioStreamManager(output_sample_rate=24000)
        try:
            # 2.0 seconds of audio
            long_audio = np.zeros(int(24000 * 2.0), dtype=np.float32)

            start_t = time.time()
            manager.play(long_audio, sample_rate=24000, blocking=False)
            launch_elapsed = time.time() - start_t
            # Non-blocking launch must return in < 50ms
            self.assertLess(launch_elapsed, 0.05)

            time.sleep(0.05)
            self.assertTrue(manager.is_playing(), "Audio playback should be active")

            # Test immediate interruption
            stop_start = time.time()
            manager.stop_playback()
            stop_elapsed = (time.time() - stop_start) * 1000

            self.assertFalse(manager.is_playing(), "Audio playback should be halted")
            self.assertLess(stop_elapsed, 60.0, f"Interruption took too long: {stop_elapsed:.1f}ms")
        finally:
            manager.close()

    @pytest.mark.live
    def test_concurrent_mic_capture_while_playing(self):
        """Microphone capture and audio playback must operate concurrently (full duplex)."""
        manager = AudioStreamManager(input_sample_rate=16000, output_sample_rate=24000)
        try:
            # 1. Start microphone recording
            manager.start_recording()
            self.assertTrue(manager.is_recording())

            # 2. Start non-blocking playback of 1.2s audio
            audio = np.zeros(int(24000 * 1.2), dtype=np.float32)
            manager.play(audio, sample_rate=24000, blocking=False)
            self.assertTrue(manager.is_playing())

            # 3. Verify microphone captures chunks WHILE audio is playing
            time.sleep(0.2)
            self.assertTrue(manager.is_playing())
            chunk_during_play = manager.read_chunk(timeout=0.8)
            self.assertIsNotNone(chunk_during_play, "Should capture audio while playback is active")

            # 4. Wait for playback completion
            completed = manager.wait_playback(timeout=2.0)
            self.assertTrue(completed)
            self.assertFalse(manager.is_playing())

            # 5. Microphone still active after playback finishes
            self.assertTrue(manager.is_recording())
            chunk_after_play = manager.read_chunk(timeout=0.8)
            self.assertIsNotNone(chunk_after_play, "Should capture audio after playback finishes")
        finally:
            manager.close()

    def test_close_without_active_stream_skips_sounddevice_init(self):
        """Idle close()/stop_playback() must not fail when PortAudio is unavailable."""
        import sys
        from unittest.mock import patch

        manager = AudioStreamManager(input_sample_rate=16000, output_sample_rate=24000)
        with patch.dict(sys.modules, {"sounddevice": None}):
            manager.stop_playback()
            manager.close()


if __name__ == "__main__":
    unittest.main()
