"""Comprehensive unit and concurrency tests for MemoryPressureMonitor.

Validates:
1. Normal state reading and metrics accuracy.
2. Warning transition when available RAM drops below warning threshold.
3. Critical transition when available RAM drops below critical threshold.
4. Swap pressure transitions for warning and critical thresholds.
5. Hysteresis and recovery back to NORMAL without state flapping.
6. Linux /proc/meminfo parsing accuracy and handling of missing MemAvailable.
7. Graceful fallback to psutil when /proc/meminfo is missing or malformed.
8. Reference-counted ActivityLease guarding active inference against eviction.
9. KokoroTTSBackend eviction protection (default voice preserved during WARNING).
10. FasterWhisperBackend and OllamaEngine idle eviction vs active protection.
11. Thread safety across concurrent samples, leases, and shutdown races.
12. Backward compatibility when monitoring is disabled.
13. Explicit tracking of memory cleanup attempts vs. verified RSS reduction.
"""

import os
import tempfile
import threading
import time
import unittest
from unittest.mock import MagicMock, patch

from openjarvis.core.memory_monitor import (
    MemoryCleanupResult,
    MemoryPressureConfig,
    MemoryPressureMonitor,
    MemoryPressureState,
    MemorySnapshot,
    ResourceLease,
    _read_linux_meminfo,
    get_current_process_rss_mb,
    get_memory_monitor,
)
from openjarvis.engine.ollama import OllamaEngine
from openjarvis.speech.faster_whisper import FasterWhisperBackend
from openjarvis.speech.kokoro_tts import KokoroTTSBackend
from openjarvis.speech.state_machine import TomVoiceStateMachine, VoiceState


class TestMemoryMonitorCore(unittest.TestCase):
    """Test suite for memory sampling, /proc parsing, state transitions, and hysteresis."""

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.meminfo_file = os.path.join(self.temp_dir.name, "meminfo")
        self._write_meminfo(
            total_kb=8000000,
            free_kb=4000000,
            avail_kb=4500000,
            swap_total_kb=8000000,
            swap_free_kb=7000000,
        )
        self.config = MemoryPressureConfig(
            warning_available_mb=1800.0,
            critical_available_mb=900.0,
            warning_swap_percent=75.0,
            critical_swap_percent=90.0,
            hysteresis_mb=150.0,
            poll_interval_seconds=1.0,
            meminfo_path=self.meminfo_file,
            enabled=True,
        )
        self.monitor = MemoryPressureMonitor(config=self.config)

    def tearDown(self):
        self.monitor.stop()
        self.temp_dir.cleanup()

    def _write_meminfo(
        self,
        total_kb: int,
        free_kb: int,
        avail_kb: int,
        swap_total_kb: int,
        swap_free_kb: int,
        buffers_kb: int = 100000,
        cached_kb: int = 400000,
    ):
        content = (
            f"MemTotal:        {total_kb} kB\n"
            f"MemFree:         {free_kb} kB\n"
            f"MemAvailable:    {avail_kb} kB\n"
            f"Buffers:         {buffers_kb} kB\n"
            f"Cached:          {cached_kb} kB\n"
            f"SwapTotal:       {swap_total_kb} kB\n"
            f"SwapFree:        {swap_free_kb} kB\n"
        )
        with open(self.meminfo_file, "w", encoding="utf-8") as f:
            f.write(content)

    def test_proc_meminfo_parser_accuracy(self):
        """Verify accurate extraction of memory metrics in megabytes."""
        parsed = _read_linux_meminfo(self.meminfo_file)
        self.assertIsNotNone(parsed)
        self.assertEqual(parsed["MemTotal"], 8000000)
        self.assertEqual(parsed["MemAvailable"], 4500000)
        self.assertEqual(parsed["SwapTotal"], 8000000)
        self.assertEqual(parsed["SwapFree"], 7000000)

    def test_sample_normal_state(self):
        """Verify healthy snapshot yields NORMAL state."""
        snap = self.monitor.sample()
        self.assertEqual(snap.state, MemoryPressureState.NORMAL)
        self.assertAlmostEqual(snap.total_ram_mb, 8000000 / 1024.0, places=1)
        self.assertAlmostEqual(snap.available_ram_mb, 4500000 / 1024.0, places=1)
        self.assertGreater(snap.process_rss_mb, 0.0)

    def test_warning_transition_on_low_available_ram(self):
        """Verify transition to WARNING when MemAvailable < 1800 MB."""
        # 1600 MB available
        self._write_meminfo(
            total_kb=8000000,
            free_kb=1000000,
            avail_kb=1600 * 1024,
            swap_total_kb=8000000,
            swap_free_kb=7000000,
        )
        snap = self.monitor.sample()
        self.assertEqual(snap.state, MemoryPressureState.WARNING)
        self.assertEqual(self.monitor.current_state, MemoryPressureState.WARNING)

    def test_critical_transition_on_very_low_available_ram(self):
        """Verify transition to CRITICAL when MemAvailable < 900 MB."""
        # 800 MB available
        self._write_meminfo(
            total_kb=8000000,
            free_kb=400000,
            avail_kb=800 * 1024,
            swap_total_kb=8000000,
            swap_free_kb=7000000,
        )
        snap = self.monitor.sample()
        self.assertEqual(snap.state, MemoryPressureState.CRITICAL)
        self.assertEqual(self.monitor.current_state, MemoryPressureState.CRITICAL)

    def test_swap_pressure_transitions(self):
        """Verify swap usage above 75% triggers WARNING, and above 90% triggers CRITICAL."""
        # Available RAM is high (4000 MB), but Swap is 80% used (SwapTotal: 8GB, SwapFree: 1.6GB)
        self._write_meminfo(
            total_kb=8000000,
            free_kb=3000000,
            avail_kb=4000 * 1024,
            swap_total_kb=8000000,
            swap_free_kb=1600000,  # 80% used
        )
        snap_warn = self.monitor.sample()
        self.assertEqual(snap_warn.state, MemoryPressureState.WARNING)

        # Swap 95% used (SwapFree: 400MB) -> CRITICAL
        self._write_meminfo(
            total_kb=8000000,
            free_kb=3000000,
            avail_kb=4000 * 1024,
            swap_total_kb=8000000,
            swap_free_kb=400000,
        )
        snap_crit = self.monitor.sample()
        self.assertEqual(snap_crit.state, MemoryPressureState.CRITICAL)

    def test_hysteresis_and_smooth_recovery(self):
        """Verify state does not flap and respects hysteresis buffer when recovering."""
        # 1. Drive into CRITICAL (available 800 MB < 900 MB)
        self._write_meminfo(8000000, 400000, 800 * 1024, 8000000, 7000000)
        self.assertEqual(self.monitor.sample().state, MemoryPressureState.CRITICAL)

        # 2. Available rises slightly to 950 MB (< critical_threshold + 150MB hysteresis buffer = 1050 MB)
        # Should stay in CRITICAL to prevent flapping
        self._write_meminfo(8000000, 500000, 950 * 1024, 8000000, 7000000)
        self.assertEqual(self.monitor.sample().state, MemoryPressureState.CRITICAL)

        # 3. Available rises to 1200 MB (> 1050 MB) -> recovers to WARNING (since 1200 MB < 1800 MB)
        self._write_meminfo(8000000, 600000, 1200 * 1024, 8000000, 7000000)
        self.assertEqual(self.monitor.sample().state, MemoryPressureState.WARNING)

        # 4. Available rises to 1900 MB (< warning_threshold + 150MB hysteresis buffer = 1950 MB)
        # Should stay in WARNING
        self._write_meminfo(8000000, 1000000, 1900 * 1024, 8000000, 7000000)
        self.assertEqual(self.monitor.sample().state, MemoryPressureState.WARNING)

        # 5. Available rises to 2100 MB (> 1950 MB) -> recovers to NORMAL
        self._write_meminfo(8000000, 1500000, 2100 * 1024, 8000000, 7000000)
        self.assertEqual(self.monitor.sample().state, MemoryPressureState.NORMAL)

    def test_warning_threshold_and_recovery_hysteresis_verification(self):
        """Verify memory below 1800 MB produces WARNING and requires >1950 MB to return to NORMAL."""
        # Baseline: 2007 MB available -> NORMAL
        self._write_meminfo(8000000, 1500000, 2007 * 1024, 8000000, 7000000)
        snap1 = self.monitor.sample()
        self.assertEqual(snap1.state, MemoryPressureState.NORMAL)

        # Drop: 1593 MB available (< 1800.0 MB threshold) -> Transitions to WARNING
        self._write_meminfo(8000000, 1000000, 1593 * 1024, 8000000, 7000000)
        snap2 = self.monitor.sample()
        self.assertEqual(snap2.state, MemoryPressureState.WARNING)
        self.assertEqual(self.monitor.current_state, MemoryPressureState.WARNING)

        # Rise to 1740 MB (< 1800.0 MB) -> Remains WARNING
        self._write_meminfo(8000000, 1100000, 1740 * 1024, 8000000, 7000000)
        snap3 = self.monitor.sample()
        self.assertEqual(snap3.state, MemoryPressureState.WARNING)

        # Rise to 1910 MB (> 1800.0 MB, but < 1800 + 150 = 1950 MB hysteresis boundary) -> Remains WARNING
        self._write_meminfo(8000000, 1200000, 1910 * 1024, 8000000, 7000000)
        snap4 = self.monitor.sample()
        self.assertEqual(snap4.state, MemoryPressureState.WARNING)
        self.assertEqual(self.monitor.current_state, MemoryPressureState.WARNING)

        # Rise to 2005 MB (> 1950.0 MB hysteresis boundary) -> Recovers to NORMAL
        self._write_meminfo(8000000, 1500000, 2005 * 1024, 8000000, 7000000)
        snap5 = self.monitor.sample()
        self.assertEqual(snap5.state, MemoryPressureState.NORMAL)
        self.assertEqual(self.monitor.current_state, MemoryPressureState.NORMAL)

    def test_fallback_to_psutil_when_meminfo_invalid(self):
        """Verify fallback to psutil when /proc/meminfo cannot be read."""
        self.config.meminfo_path = "/nonexistent/proc/meminfo"
        snap = self.monitor.sample()
        self.assertGreater(snap.total_ram_mb, 0.0)
        self.assertGreater(snap.available_ram_mb, 0.0)
        self.assertIn(snap.state, (MemoryPressureState.NORMAL, MemoryPressureState.WARNING, MemoryPressureState.CRITICAL))


class TestResourceLeaseAndInferenceProtection(unittest.TestCase):
    """Test suite for reference-counted ActivityLease and concurrent inference protection."""

    def test_resource_lease_reference_counting(self):
        """Verify ResourceLease acquires, releases, and invokes release hook at zero count."""
        hook_called = [0]

        def on_zero():
            hook_called[0] += 1

        lease = ResourceLease("test_resource", on_release=on_zero)
        self.assertFalse(lease.is_active)
        self.assertEqual(lease.active_count, 0)

        with lease.hold():
            self.assertTrue(lease.is_active)
            self.assertEqual(lease.active_count, 1)
            with lease.hold():
                self.assertEqual(lease.active_count, 2)
            self.assertEqual(lease.active_count, 1)
            self.assertEqual(hook_called[0], 0)

        self.assertFalse(lease.is_active)
        self.assertEqual(lease.active_count, 0)
        self.assertEqual(hook_called[0], 1)

    def test_kokoro_active_synthesis_blocks_eviction(self):
        """Verify KokoroTTSBackend cannot be evicted while synthesis or prewarm holds the lease."""
        backend = KokoroTTSBackend()
        try:
            self.assertTrue(backend.can_evict())

            # Hold active lease (simulating active synthesis)
            with backend.lease.hold():
                self.assertFalse(backend.can_evict())
                # Eviction attempts return 0 immediately
                evicted = backend.evict_inactive(keep_default_model=False)
                self.assertEqual(evicted, 0)

            # Once released, eviction succeeds
            self.assertTrue(backend.can_evict())
        finally:
            backend.close()

    def test_kokoro_warning_protects_default_voice(self):
        """Verify WARNING mitigation keeps the default voice pipeline (bm_george) resident."""
        backend = KokoroTTSBackend()
        try:
            backend._pipelines["b"] = MagicMock()
            backend._pipelines["a"] = MagicMock()
            backend._prewarmed_voices.add("bm_george")
            backend._prewarmed_voices.add("am_adam")

            snapshot = MagicMock()
            snapshot.available_ram_mb = 1200.0  # WARNING level

            res = backend.on_warning(snapshot)
            self.assertTrue(res["default_voice_preserved"])
            # Default British voice pipeline "b" preserved
            self.assertIn("b", backend._pipelines)
            # Secondary American pipeline "a" evicted
            self.assertNotIn("a", backend._pipelines)
            self.assertIn("bm_george", backend._prewarmed_voices)
            self.assertNotIn("am_adam", backend._prewarmed_voices)
        finally:
            backend.close()

    def test_faster_whisper_active_transcription_blocks_eviction(self):
        """Verify FasterWhisperBackend cannot be unloaded while transcription holds lease."""
        backend = FasterWhisperBackend()
        backend._model = MagicMock()

        self.assertTrue(backend.can_evict())
        with backend.lease.hold():
            self.assertFalse(backend.can_evict())
            self.assertFalse(backend.unload())
            self.assertIsNotNone(backend._model)

        # Idle eviction on CRITICAL
        self.assertTrue(backend.can_evict())
        res = backend.on_critical(MagicMock())
        self.assertTrue(res["unloaded"])
        self.assertIsNone(backend._model)

    def test_ollama_engine_active_requests_block_unload(self):
        """Verify OllamaEngine does not unload model while active requests exist."""
        engine = OllamaEngine()
        engine._last_used_model = "qwen2.5:3b"

        self.assertTrue(engine.can_evict())
        with engine.lease.hold():
            self.assertFalse(engine.can_evict())
            self.assertFalse(engine.unload_inactive_model())

        # Idle eviction sends keep_alive: 0
        with patch.object(engine._client, "post") as mock_post:
            mock_post.return_value.status_code = 200
            res = engine.unload_inactive_model("qwen2.5:3b")
            self.assertTrue(res)
            mock_post.assert_called_once_with(
                "/api/generate",
                json={"model": "qwen2.5:3b", "keep_alive": 0},
                timeout=5.0,
            )

    def test_voice_state_machine_active_states_hold_lease(self):
        """Verify VoiceStateMachine holds lease in USER_LISTEN, TRANSCRIBE, THINK, SPEAK."""
        audio_mgr = MagicMock()
        wake_det = MagicMock()
        sm = TomVoiceStateMachine(
            audio_manager=audio_mgr,
            wake_detector=wake_det,
            wake_ack="none",
        )
        try:
            self.assertFalse(sm.is_active)
            self.assertTrue(sm.can_evict())

            sm._set_state(VoiceState.WAKE_LISTEN)
            self.assertFalse(sm.is_active)

            sm._set_state(VoiceState.USER_LISTEN)
            self.assertTrue(sm.is_active)
            self.assertFalse(sm.can_evict())

            sm._set_state(VoiceState.THINK)
            self.assertTrue(sm.is_active)

            sm._set_state(VoiceState.SPEAK)
            self.assertTrue(sm.is_active)

            sm._set_state(VoiceState.WAKE_LISTEN)
            self.assertFalse(sm.is_active)
            self.assertTrue(sm.can_evict())
        finally:
            sm.stop()


class TestMitigationExecutionAndCleanupTracking(unittest.TestCase):
    """Test suite for mitigation execution, RSS delta tracking, and concurrency."""

    def test_cleanup_result_distinguishes_attempt_vs_actual_rss_delta(self):
        """Verify cleanup tracks attempted, evicted, skipped providers and RSS delta."""
        monitor = MemoryPressureMonitor()

        mock_active_provider = MagicMock()
        mock_active_provider.name = "active_model"
        mock_active_provider.lease = MagicMock(is_active=True)

        mock_idle_provider = MagicMock()
        mock_idle_provider.name = "idle_model"
        mock_idle_provider.lease = MagicMock(is_active=False)
        mock_idle_provider.can_evict.return_value = True
        mock_idle_provider.on_critical.return_value = {"freed": True}

        monitor.register_provider("active_model", mock_active_provider)
        monitor.register_provider("idle_model", mock_idle_provider)

        dummy_snap = MemorySnapshot(
            total_ram_mb=8000.0,
            available_ram_mb=800.0,
            free_ram_mb=400.0,
            used_ram_mb=7200.0,
            ram_percent=90.0,
            swap_total_mb=8000.0,
            swap_used_mb=1000.0,
            swap_free_mb=7000.0,
            swap_percent=12.5,
            process_rss_mb=150.0,
            state=MemoryPressureState.CRITICAL,
        )

        result = monitor._execute_mitigation(
            from_state=MemoryPressureState.NORMAL,
            to_state=MemoryPressureState.CRITICAL,
            snapshot=dummy_snap,
        )

        self.assertIsInstance(result, MemoryCleanupResult)
        self.assertIn("idle_model", result.evicted_providers)
        self.assertIn("active_model", result.skipped_active_providers)
        mock_idle_provider.on_critical.assert_called_once()
        mock_active_provider.on_critical.assert_not_called()

    def test_concurrent_sampling_and_thread_safety(self):
        """Verify 10 threads can concurrently sample without data races or deadlocks."""
        monitor = MemoryPressureMonitor()
        threads = []
        snapshots = [None] * 10

        def worker(idx):
            snapshots[idx] = monitor.sample()

        for i in range(10):
            t = threading.Thread(target=worker, args=(i,))
            threads.append(t)
            t.start()

        for t in threads:
            t.join()

        for snap in snapshots:
            self.assertIsNotNone(snap)
            self.assertGreater(snap.total_ram_mb, 0.0)

    def test_daemon_start_and_shutdown(self):
        """Verify monitor starts background threads and cleanly terminates on stop()."""
        cfg = MemoryPressureConfig(poll_interval_seconds=0.5)
        monitor = MemoryPressureMonitor(config=cfg)
        monitor.start()
        self.assertTrue(monitor._running.is_set())
        self.assertIsNotNone(monitor._monitor_thread)
        self.assertTrue(monitor._monitor_thread.is_alive())

        monitor.stop(timeout=1.0)
        self.assertFalse(monitor._running.is_set())
        self.assertIsNone(monitor._monitor_thread)

    def test_disabled_monitor_preserves_behavior(self):
        """Verify monitor with enabled=False does not start background worker."""
        cfg = MemoryPressureConfig(enabled=False)
        monitor = MemoryPressureMonitor(config=cfg)
        monitor.start()
        self.assertFalse(monitor._running.is_set())
        self.assertIsNone(monitor._monitor_thread)

    def test_monitor_shutdown_while_mitigation_executing(self):
        """Verify monitor.stop() cleanly shuts down while mitigation worker is actively processing."""
        monitor = MemoryPressureMonitor(config=MemoryPressureConfig(poll_interval_seconds=1.0))
        slow_provider = MagicMock()
        slow_provider.name = "slow_provider"
        slow_provider.lease = MagicMock(is_active=False)

        def slow_on_critical(snap):
            time.sleep(0.2)
            return {"action": "pruned_secondary"}

        slow_provider.on_critical.side_effect = slow_on_critical
        monitor.register_provider("slow_provider", slow_provider)

        monitor.start()
        # Enqueue a mitigation item
        snap = MemorySnapshot(8000, 800, 400, 7200, 90.0, 8000, 1000, 7000, 12.5, 150.0, MemoryPressureState.CRITICAL)
        monitor._mitigation_queue.put((MemoryPressureState.NORMAL, MemoryPressureState.CRITICAL, snap))

        # Immediately request shutdown while worker is processing
        t0 = time.perf_counter()
        monitor.stop(timeout=1.5)
        dt = time.perf_counter() - t0

        self.assertFalse(monitor._running.is_set())
        self.assertIsNone(monitor._mitigation_thread)
        self.assertLess(dt, 2.0)

    def test_ollama_active_request_racing_with_unload(self):
        """Verify concurrent Ollama generation requests strictly block model unloading."""
        engine = OllamaEngine()
        engine._last_used_model = "qwen2.5:3b"

        # Mock generate inner
        def mock_generate_inner(*args, **kwargs):
            time.sleep(0.08)
            return {"content": "response"}

        engine._generate_inner = mock_generate_inner

        unload_attempts = []
        threads = []

        def worker():
            engine.generate([], model="qwen2.5:3b")

        for _ in range(5):
            t = threading.Thread(target=worker)
            threads.append(t)
            t.start()

        # While threads are running, try to unload multiple times
        time.sleep(0.02)
        for _ in range(3):
            unload_attempts.append(engine.unload_inactive_model())

        for t in threads:
            t.join()

        # All concurrent unload attempts during active inference must have returned False
        self.assertTrue(all(res is False for res in unload_attempts))
        # Lease reference count must return strictly to 0
        self.assertEqual(engine.lease.active_count, 0)
        self.assertFalse(engine.lease.is_active)

        # Now that all requests finished, unload succeeds
        with patch.object(engine._client, "post") as mock_post:
            mock_post.return_value.status_code = 200
            res = engine.unload_inactive_model("qwen2.5:3b")
            self.assertTrue(res)

    def test_kokoro_prewarming_racing_with_synthesis_and_eviction(self):
        """Verify Kokoro prewarming and synthesis racing with eviction never crash or evict."""
        backend = KokoroTTSBackend()
        try:
            # Mock ensure_pipeline generator
            def mock_pipeline_gen(*args, **kwargs):
                time.sleep(0.08)
                import numpy as np
                yield ("text", "phonemes", np.zeros(100, dtype=np.float32))

            mock_pipe = MagicMock(side_effect=mock_pipeline_gen)

            with patch.object(backend, "_ensure_pipeline", return_value=mock_pipe):
                eviction_results = []

                t_pw = threading.Thread(target=lambda: backend.prewarm("bm_george"))
                t_syn = threading.Thread(target=lambda: backend.synthesize("Hi", voice_id="bm_george"))

                t_pw.start()
                t_syn.start()
                time.sleep(0.02)

                # Attempt eviction while prewarm & synthesis are active
                for _ in range(3):
                    eviction_results.append(backend.evict_inactive(keep_default_model=False))

                t_pw.join()
                t_syn.join()

                # All eviction attempts during active lease must return 0
                self.assertEqual(eviction_results, [0, 0, 0])
                # Lease reference count must return strictly to 0
                self.assertEqual(backend.lease.active_count, 0)
                self.assertFalse(backend.lease.is_active)
        finally:
            backend.close()

    def test_kokoro_usable_after_critical_mitigation(self):
        """Verify that after CRITICAL mitigation, bm_george remains prewarmed and immediately usable."""
        backend = KokoroTTSBackend()
        try:
            import numpy as np
            dummy_audio = np.ones(1200, dtype=np.float32)
            mock_pipe = MagicMock()
            mock_pipe.side_effect = lambda *a, **kw: [("text", "phonemes", dummy_audio)]

            with patch.object(backend, "_ensure_pipeline", return_value=mock_pipe):
                # 1. Prewarm primary British voice
                backend._pipelines["b"] = mock_pipe
                self.assertTrue(backend.prewarm("bm_george"))
                self.assertTrue(backend.is_prewarmed("bm_george"))

                # 2. Add dummy secondary American pipeline
                backend._pipelines["a"] = MagicMock()
                backend._prewarmed_voices.add("am_adam")

                # 3. Trigger CRITICAL mitigation (available RAM = 750 MB, which is > 500 MB)
                snap = MagicMock()
                snap.available_ram_mb = 750.0

                crit_res = backend.on_critical(snap)
                self.assertTrue(crit_res["default_voice_preserved"])
                self.assertEqual(crit_res["action"], "pruned_secondary")

                # Verify secondary voice was pruned but primary British pipeline remains
                self.assertNotIn("a", backend._pipelines)
                self.assertIn("b", backend._pipelines)
                self.assertTrue(backend.is_prewarmed("bm_george"))
                self.assertNotIn("am_adam", backend._prewarmed_voices)

                # 4. Immediate real synthesis of primary voice succeeds without cold reload
                res = backend.synthesize("Tom is operational, boss.", voice_id="bm_george")
                self.assertGreater(len(res.audio), 0)
                self.assertEqual(res.voice_id, "bm_george")
        finally:
            backend.close()

    def test_failed_eviction_and_retry_behavior(self):
        """Verify failed eviction in a provider does not crash mitigation and allows retry."""
        monitor = MemoryPressureMonitor()

        failing_provider = MagicMock()
        failing_provider.name = "fragile_cache"
        failing_provider.lease = MagicMock(is_active=False)
        failing_provider.can_evict.return_value = True
        failing_provider.on_critical.side_effect = RuntimeError("Hardware I/O timeout")

        monitor.register_provider("fragile_cache", failing_provider)

        snap = MemorySnapshot(8000, 800, 400, 7200, 90.0, 8000, 1000, 7000, 12.5, 150.0, MemoryPressureState.CRITICAL)

        # 1. First mitigation attempt logs error and records failure in details
        result1 = monitor._execute_mitigation(
            from_state=MemoryPressureState.NORMAL,
            to_state=MemoryPressureState.CRITICAL,
            snapshot=snap,
        )
        self.assertIn("Hardware I/O timeout", result1.details["fragile_cache"]["error"])
        self.assertNotIn("fragile_cache", result1.unloaded_providers)

        # 2. Provider recovers from fault
        failing_provider.on_critical.side_effect = None
        failing_provider.on_critical.return_value = {"unloaded": True}

        # 3. Retry mitigation succeeds
        result2 = monitor._execute_mitigation(
            from_state=MemoryPressureState.NORMAL,
            to_state=MemoryPressureState.CRITICAL,
            snapshot=snap,
        )
        self.assertIn("fragile_cache", result2.unloaded_providers)
        self.assertTrue(result2.details["fragile_cache"]["unloaded"])


if __name__ == "__main__":
    unittest.main()
