"""Memory Pressure Monitoring and Resource Protection for Tom / OpenJarvis.

Designed specifically for 8 GB RAM Linux environments running concurrent
local speech (Faster-Whisper, Kokoro TTS) and CPU LLM inference (Ollama).

Features:
- Linux /proc/meminfo kernel reader prioritizing MemAvailable over raw MemFree
- Three-state pressure model: NORMAL -> WARNING -> CRITICAL
- Reference-counted ActivityLease / ResourceLease guards preventing active model eviction
- Asynchronous, non-blocking mitigation dispatch to protect real-time audio threads
- Explicit tracking of memory cleanup attempts vs. verified RSS reduction
- Thread-safe state transitions with hysteresis to eliminate flapping
- Opt-out/disabled mode preserving full backward compatibility
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from enum import Enum
import gc
import logging
import os
from pathlib import Path
import queue
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Protocol, runtime_checkable

logger = logging.getLogger(__name__)


class MemoryPressureState(str, Enum):
    """Memory pressure levels for resource scheduling."""

    NORMAL = "NORMAL"
    WARNING = "WARNING"
    CRITICAL = "CRITICAL"


class ResourceLease:
    """Reference-counted lease guarding a resource against eviction while active."""

    def __init__(self, name: str, on_release: Optional[Callable[[], None]] = None) -> None:
        self.name = name
        self._lock = threading.Lock()
        self._active_count = 0
        self._on_release = on_release

    @property
    def is_active(self) -> bool:
        """True if one or more callers currently hold this lease."""
        with self._lock:
            return self._active_count > 0

    @property
    def active_count(self) -> int:
        """Current number of active lease holders."""
        with self._lock:
            return self._active_count

    def acquire(self) -> None:
        """Acquire lease reference."""
        with self._lock:
            self._active_count += 1

    def release(self) -> None:
        """Release lease reference. Triggers on_release when count reaches zero."""
        trigger = False
        with self._lock:
            if self._active_count > 0:
                self._active_count -= 1
            if self._active_count == 0:
                trigger = True

        if trigger and self._on_release is not None:
            try:
                self._on_release()
            except Exception as exc:
                logger.debug("Lease release hook for %r failed: %s", self.name, exc)

    @contextmanager
    def hold(self):
        """Context manager to hold a resource lease for the duration of a block."""
        self.acquire()
        try:
            yield self
        finally:
            self.release()


@runtime_checkable
class MemoryResourceProvider(Protocol):
    """Interface for components that can release memory under pressure."""

    name: str
    lease: ResourceLease

    def can_evict(self) -> bool:
        """Return True if safe to evict or prune resources right now."""
        ...

    def on_warning(self, snapshot: "MemorySnapshot") -> Dict[str, Any]:
        """Soft mitigation: release cached temporary items, run GC."""
        ...

    def on_critical(self, snapshot: "MemorySnapshot") -> Dict[str, Any]:
        """Hard mitigation: evict idle models or pipelines."""
        ...


@dataclass(slots=True)
class MemorySnapshot:
    """Detailed memory and swap status snapshot."""

    total_ram_mb: float
    available_ram_mb: float
    free_ram_mb: float
    used_ram_mb: float
    ram_percent: float
    swap_total_mb: float
    swap_used_mb: float
    swap_free_mb: float
    swap_percent: float
    process_rss_mb: float
    state: MemoryPressureState
    timestamp: float = field(default_factory=time.time)

    def to_dict(self) -> Dict[str, Any]:
        data = asdict(self)
        data["state"] = self.state.value
        return data


@dataclass(slots=True)
class MemoryCleanupResult:
    """Record of a memory mitigation attempt and its verified RSS impact."""

    timestamp: float
    from_state: MemoryPressureState
    to_state: MemoryPressureState
    rss_before_mb: float
    rss_after_mb: float
    rss_delta_mb: float  # Positive means process RSS was reduced
    attempted_providers: List[str]
    unloaded_providers: List[str]
    pruned_providers: List[str]
    skipped_active_providers: List[str]
    details: Dict[str, Any]

    @property
    def evicted_providers(self) -> List[str]:
        """Combined list of unloaded and pruned providers for backward compatibility."""
        return self.unloaded_providers + self.pruned_providers

    def to_dict(self) -> Dict[str, Any]:
        return {
            "timestamp": self.timestamp,
            "from_state": self.from_state.value,
            "to_state": self.to_state.value,
            "rss_before_mb": round(self.rss_before_mb, 2),
            "rss_after_mb": round(self.rss_after_mb, 2),
            "rss_delta_mb": round(self.rss_delta_mb, 2),
            "attempted_providers": self.attempted_providers,
            "unloaded_providers": self.unloaded_providers,
            "pruned_providers": self.pruned_providers,
            "evicted_providers": self.evicted_providers,
            "skipped_active_providers": self.skipped_active_providers,
            "details": self.details,
        }


@dataclass(slots=True)
class MemoryPressureConfig:
    """Configurable thresholds for memory pressure monitoring."""

    warning_available_mb: float = 1800.0
    critical_available_mb: float = 900.0
    warning_swap_percent: float = 75.0
    critical_swap_percent: float = 90.0
    hysteresis_mb: float = 150.0
    poll_interval_seconds: float = 5.0
    enabled: bool = True
    meminfo_path: str = "/proc/meminfo"


def _read_linux_meminfo(path: str = "/proc/meminfo") -> Optional[Dict[str, int]]:
    """Parse Linux /proc/meminfo for memory metrics in kilobytes.

    Returns None if the path does not exist, is unreadable, or malformed.
    """
    try:
        metrics: Dict[str, int] = {}
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                if ":" not in line:
                    continue
                key, rest = line.split(":", 1)
                parts = rest.strip().split()
                if parts:
                    try:
                        metrics[key.strip()] = int(parts[0])
                    except ValueError:
                        pass
        if "MemTotal" in metrics:
            return metrics
        return None
    except Exception as exc:
        logger.debug("Failed reading meminfo from %s: %s", path, exc)
        return None


def get_current_process_rss_mb() -> float:
    """Get current process RSS in MB using /proc/self/statm with psutil fallback."""
    try:
        with open("/proc/self/statm", "r", encoding="utf-8") as f:
            fields = f.read().split()
            if len(fields) >= 2:
                resident_pages = int(fields[1])
                page_size = os.sysconf("SC_PAGE_SIZE")
                return (resident_pages * page_size) / (1024.0 * 1024.0)
    except Exception:
        pass

    try:
        import psutil
        return psutil.Process(os.getpid()).memory_info().rss / (1024.0 * 1024.0)
    except Exception:
        return 0.0


class MemoryPressureMonitor:
    """Thread-safe resource manager monitoring memory and coordinating eviction."""

    def __init__(self, config: Optional[MemoryPressureConfig] = None) -> None:
        self.config = config or MemoryPressureConfig()
        self._lock = threading.RLock()
        self._current_state = MemoryPressureState.NORMAL
        self._last_state_change: float = time.time()
        self._providers: Dict[str, Any] = {}
        self._listeners: List[Callable[[MemorySnapshot, Optional[MemoryCleanupResult]], None]] = []

        # Worker state
        self._running = threading.Event()
        self._monitor_thread: Optional[threading.Thread] = None
        self._mitigation_queue: queue.Queue = queue.Queue()
        self._mitigation_thread: Optional[threading.Thread] = None

        # History tracking
        self._history: List[MemorySnapshot] = []
        self._cleanup_history: List[MemoryCleanupResult] = []
        self._max_history = 100

    @property
    def current_state(self) -> MemoryPressureState:
        with self._lock:
            return self._current_state

    @property
    def last_state_change(self) -> float:
        with self._lock:
            return self._last_state_change

    def register_provider(self, name: str, provider: Any) -> None:
        """Register a resource provider capable of mitigating memory pressure."""
        with self._lock:
            self._providers[name] = provider
            logger.debug("Registered memory resource provider %r", name)

    def unregister_provider(self, name: str) -> None:
        """Unregister a memory resource provider."""
        with self._lock:
            self._providers.pop(name, None)
            logger.debug("Unregistered memory resource provider %r", name)

    def add_listener(
        self,
        callback: Callable[[MemorySnapshot, Optional[MemoryCleanupResult]], None],
    ) -> None:
        """Add a callback invoked on snapshot or state transitions."""
        with self._lock:
            if callback not in self._listeners:
                self._listeners.append(callback)

    def remove_listener(
        self,
        callback: Callable[[MemorySnapshot, Optional[MemoryCleanupResult]], None],
    ) -> None:
        """Remove a previously registered listener callback."""
        with self._lock:
            if callback in self._listeners:
                self._listeners.remove(callback)

    def sample(self) -> MemorySnapshot:
        """Take an immediate reading of system and process memory metrics."""
        cfg = self.config
        raw = _read_linux_meminfo(cfg.meminfo_path) if cfg.meminfo_path else None

        if raw is not None:
            total_kb = raw.get("MemTotal", 0)
            free_kb = raw.get("MemFree", 0)
            # Linux 3.14+ provides MemAvailable; fallback to Free + Buffers + Cached
            if "MemAvailable" in raw:
                avail_kb = raw["MemAvailable"]
            else:
                avail_kb = free_kb + raw.get("Buffers", 0) + raw.get("Cached", 0)

            total_mb = total_kb / 1024.0
            avail_mb = avail_kb / 1024.0
            free_mb = free_kb / 1024.0
            used_mb = max(0.0, total_mb - avail_mb)
            ram_pct = (used_mb / total_mb * 100.0) if total_mb > 0 else 0.0

            swap_tot_kb = raw.get("SwapTotal", 0)
            swap_free_kb = raw.get("SwapFree", 0)
            swap_tot_mb = swap_tot_kb / 1024.0
            swap_free_mb = swap_free_kb / 1024.0
            swap_used_mb = max(0.0, swap_tot_mb - swap_free_mb)
            swap_pct = (swap_used_mb / swap_tot_mb * 100.0) if swap_tot_mb > 0 else 0.0
        else:
            # Fallback to psutil
            try:
                import psutil
                vm = psutil.virtual_memory()
                sw = psutil.swap_memory()
                total_mb = vm.total / (1024.0 * 1024.0)
                avail_mb = vm.available / (1024.0 * 1024.0)
                free_mb = getattr(vm, "free", avail_mb) / (1024.0 * 1024.0)
                used_mb = vm.used / (1024.0 * 1024.0)
                ram_pct = vm.percent

                swap_tot_mb = sw.total / (1024.0 * 1024.0)
                swap_used_mb = sw.used / (1024.0 * 1024.0)
                swap_free_mb = sw.free / (1024.0 * 1024.0)
                swap_pct = sw.percent
            except Exception as exc:
                logger.warning("Could not sample memory metrics: %s", exc)
                total_mb = avail_mb = free_mb = used_mb = ram_pct = 0.0
                swap_tot_mb = swap_used_mb = swap_free_mb = swap_pct = 0.0

        rss_mb = get_current_process_rss_mb()

        with self._lock:
            # Compute new state using hysteresis
            new_state = self._determine_state(avail_mb, swap_pct)
            old_state = self._current_state
            if new_state != old_state:
                self._current_state = new_state
                self._last_state_change = time.time()
                logger.info(
                    "Memory pressure state transitioned from %s to %s "
                    "(Available: %.1f MB, Swap: %.1f%%, Process RSS: %.1f MB)",
                    old_state.value,
                    new_state.value,
                    avail_mb,
                    swap_pct,
                    rss_mb,
                )

            snapshot = MemorySnapshot(
                total_ram_mb=round(total_mb, 2),
                available_ram_mb=round(avail_mb, 2),
                free_ram_mb=round(free_mb, 2),
                used_ram_mb=round(used_mb, 2),
                ram_percent=round(ram_pct, 1),
                swap_total_mb=round(swap_tot_mb, 2),
                swap_used_mb=round(swap_used_mb, 2),
                swap_free_mb=round(swap_free_mb, 2),
                swap_percent=round(swap_pct, 1),
                process_rss_mb=round(rss_mb, 2),
                state=self._current_state,
            )

            self._history.append(snapshot)
            if len(self._history) > self._max_history:
                self._history.pop(0)

            # If state increased to WARNING or CRITICAL, enqueue asynchronous mitigation
            if new_state != old_state and new_state in (
                MemoryPressureState.WARNING,
                MemoryPressureState.CRITICAL,
            ):
                self._mitigation_queue.put((old_state, new_state, snapshot))

        return snapshot

    def _determine_state(self, avail_mb: float, swap_pct: float) -> MemoryPressureState:
        """Calculate state using MemAvailable and Swap with hysteresis buffers."""
        cfg = self.config
        current = self._current_state

        is_critical = (
            avail_mb <= cfg.critical_available_mb
            or swap_pct >= cfg.critical_swap_percent
        )
        if is_critical:
            return MemoryPressureState.CRITICAL

        is_warning = (
            avail_mb <= cfg.warning_available_mb
            or swap_pct >= cfg.warning_swap_percent
        )

        if current == MemoryPressureState.CRITICAL:
            # Must exceed critical threshold by hysteresis buffer before downgrading
            if (
                avail_mb > (cfg.critical_available_mb + cfg.hysteresis_mb)
                and swap_pct < (cfg.critical_swap_percent - 5.0)
            ):
                return MemoryPressureState.WARNING if is_warning else MemoryPressureState.NORMAL
            return MemoryPressureState.CRITICAL

        if current == MemoryPressureState.WARNING:
            # Must exceed warning threshold by hysteresis buffer before recovering to NORMAL
            if (
                avail_mb > (cfg.warning_available_mb + cfg.hysteresis_mb)
                and swap_pct < (cfg.warning_swap_percent - 5.0)
            ):
                return MemoryPressureState.NORMAL
            return MemoryPressureState.WARNING

        # Currently NORMAL
        if is_warning:
            return MemoryPressureState.WARNING
        return MemoryPressureState.NORMAL

    def _mitigation_worker_loop(self) -> None:
        """Asynchronous background worker executing resource mitigation."""
        while self._running.is_set():
            try:
                item = self._mitigation_queue.get(timeout=0.5)
            except queue.Empty:
                continue

            old_state, new_state, snapshot = item
            cleanup_result = self._execute_mitigation(old_state, new_state, snapshot)
            self._mitigation_queue.task_done()

            # Notify listeners of completed mitigation
            with self._lock:
                listeners = list(self._listeners)

            for cb in listeners:
                try:
                    cb(snapshot, cleanup_result)
                except Exception as exc:
                    logger.debug("Error in memory listener callback: %s", exc)

    def _execute_mitigation(
        self,
        from_state: MemoryPressureState,
        to_state: MemoryPressureState,
        snapshot: MemorySnapshot,
    ) -> MemoryCleanupResult:
        """Execute non-blocking mitigation across registered providers.

        Distinguishes cleanup attempts from actual measured RSS reduction.
        Never evicts active inference or the default voice during WARNING.
        """
        rss_before = get_current_process_rss_mb()
        attempted: List[str] = []
        unloaded: List[str] = []
        pruned: List[str] = []
        skipped_active: List[str] = []
        details: Dict[str, Any] = {}

        with self._lock:
            providers_snapshot = dict(self._providers)

        for name, provider in providers_snapshot.items():
            attempted.append(name)

            # Check reference-counted lease / active inference
            lease = getattr(provider, "lease", None)
            if lease is not None:
                is_active = bool(lease.is_active)
            else:
                is_active_attr = getattr(provider, "is_active", None)
                if callable(is_active_attr):
                    is_active = bool(is_active_attr())
                elif is_active_attr is not None:
                    is_active = bool(is_active_attr)
                else:
                    is_active = False

            if is_active:
                skipped_active.append(name)
                logger.debug(
                    "Skipping memory mitigation on %r: active workload in progress",
                    name,
                )
                continue

            can_evict_fn = getattr(provider, "can_evict", None)
            can_evict = can_evict_fn() if callable(can_evict_fn) else True
            if not can_evict:
                skipped_active.append(name)
                continue

            try:
                res: Dict[str, Any] = {}
                if to_state == MemoryPressureState.WARNING:
                    if hasattr(provider, "on_warning") and callable(provider.on_warning):
                        res = provider.on_warning(snapshot) or {}
                elif to_state == MemoryPressureState.CRITICAL:
                    if hasattr(provider, "on_critical") and callable(provider.on_critical):
                        res = provider.on_critical(snapshot) or {}
                details[name] = res

                # Accurately distinguish full unload vs cache pruning
                if res.get("action") == "unloaded_full" or res.get("unloaded") is True:
                    unloaded.append(name)
                elif res.get("action") == "pruned_secondary" or res.get("default_voice_preserved") is True:
                    pruned.append(name)
                elif res.get("evicted_pipelines", 0) > 0:
                    pruned.append(name)
                else:
                    unloaded.append(name)
            except Exception as exc:
                logger.warning("Mitigation on provider %r failed: %s", name, exc)
                details[name] = {"error": str(exc)}

        # Perform global garbage collection
        gc.collect()

        # Try releasing PyTorch CUDA memory if available
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

        rss_after = get_current_process_rss_mb()
        rss_delta = max(0.0, rss_before - rss_after)

        result = MemoryCleanupResult(
            timestamp=time.time(),
            from_state=from_state,
            to_state=to_state,
            rss_before_mb=rss_before,
            rss_after_mb=rss_after,
            rss_delta_mb=rss_delta,
            attempted_providers=attempted,
            unloaded_providers=unloaded,
            pruned_providers=pruned,
            skipped_active_providers=skipped_active,
            details=details,
        )

        logger.info(
            "Memory mitigation complete: from %s to %s | Process RSS before: %.1f MB, "
            "after: %.1f MB (Process RSS freed: %.1f MB) | Unloaded: %s | Pruned: %s | Skipped active: %s",
            from_state.value,
            to_state.value,
            rss_before,
            rss_after,
            rss_delta,
            unloaded,
            pruned,
            skipped_active,
        )

        with self._lock:
            self._cleanup_history.append(result)
            if len(self._cleanup_history) > self._max_history:
                self._cleanup_history.pop(0)

        return result

    def _monitor_loop(self) -> None:
        """Periodic background polling loop."""
        interval = max(0.5, float(self.config.poll_interval_seconds))
        while self._running.is_set():
            try:
                self.sample()
            except Exception as exc:
                logger.debug("Error in memory monitor sample: %s", exc)

            # Sleep in short increments to respond promptly to stop()
            end_time = time.time() + interval
            while self._running.is_set() and time.time() < end_time:
                time.sleep(0.2)

    def start(self) -> None:
        """Start background memory monitoring and mitigation threads."""
        if not self.config.enabled:
            logger.info("MemoryPressureMonitor is disabled by configuration.")
            return

        with self._lock:
            if self._running.is_set():
                return
            self._running.set()

            self._mitigation_thread = threading.Thread(
                target=self._mitigation_worker_loop,
                name="TomMemoryMitigationWorker",
                daemon=True,
            )
            self._mitigation_thread.start()

            self._monitor_thread = threading.Thread(
                target=self._monitor_loop,
                name="TomMemoryMonitorWorker",
                daemon=True,
            )
            self._monitor_thread.start()
            logger.info("MemoryPressureMonitor started (polling every %.1fs).", self.config.poll_interval_seconds)

    def stop(self, timeout: float = 2.0) -> None:
        """Stop background monitoring and clean up threads."""
        with self._lock:
            if not self._running.is_set():
                return
            self._running.clear()

        if self._monitor_thread and self._monitor_thread.is_alive():
            self._monitor_thread.join(timeout=timeout)
            self._monitor_thread = None

        if self._mitigation_thread and self._mitigation_thread.is_alive():
            self._mitigation_thread.join(timeout=timeout)
            self._mitigation_thread = None

        logger.info("MemoryPressureMonitor stopped.")

    def get_history(self) -> List[MemorySnapshot]:
        """Return history of collected memory snapshots."""
        with self._lock:
            return list(self._history)

    def get_cleanup_history(self) -> List[MemoryCleanupResult]:
        """Return history of memory cleanup operations."""
        with self._lock:
            return list(self._cleanup_history)


# Global singleton instance
_GLOBAL_MONITOR: Optional[MemoryPressureMonitor] = None
_GLOBAL_MONITOR_LOCK = threading.Lock()


def get_memory_monitor(config: Optional[MemoryPressureConfig] = None) -> MemoryPressureMonitor:
    """Get or create the global MemoryPressureMonitor singleton."""
    global _GLOBAL_MONITOR
    with _GLOBAL_MONITOR_LOCK:
        if _GLOBAL_MONITOR is None:
            _GLOBAL_MONITOR = MemoryPressureMonitor(config=config)
        elif config is not None:
            _GLOBAL_MONITOR.config = config
        return _GLOBAL_MONITOR
