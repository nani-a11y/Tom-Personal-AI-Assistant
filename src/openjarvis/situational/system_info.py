"""Lightweight local system information and health capabilities for Tom.

Provides safe, read-only system metrics:
- OS & kernel
- CPU & RAM usage
- Disk space
- Battery status (if available)
- Network connectivity
- Running processes (sanitized, non-sensitive)
"""

from __future__ import annotations

import logging
import os
import platform
import socket
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

import psutil

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class SystemHealth:
    """Safe system metrics snapshot."""

    os_name: str
    kernel_release: str
    architecture: str
    hostname: str
    cpu_count: int
    cpu_percent: float
    ram_total_gb: float
    ram_used_gb: float
    ram_free_gb: float
    ram_percent: float
    disk_total_gb: float
    disk_free_gb: float
    disk_percent: float
    battery_percent: Optional[float]
    battery_plugged: Optional[bool]
    battery_status_str: str
    network_connected: bool

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def get_os_release_name() -> str:
    """Read Linux distribution name from /etc/os-release if available, else platform."""
    if platform.system() == "Linux":
        os_release = Path("/etc/os-release")
        if os_release.exists():
            try:
                for line in os_release.read_text().splitlines():
                    if line.startswith("PRETTY_NAME="):
                        return line.split("=", 1)[1].strip('"\'')
            except Exception:
                pass
    return f"{platform.system()} {platform.release()}"


def check_network_connectivity() -> bool:
    """Check network connectivity via non-blocking socket test to a public DNS."""
    try:
        # Connect to Cloudflare DNS 1.1.1.1 on port 53 with a 1-second timeout
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.settimeout(1.0)
        s.connect(("1.1.1.1", 53))
        s.close()
        return True
    except Exception:
        # Fallback to local interface status
        try:
            stats = psutil.net_if_stats()
            for iface, stat in stats.items():
                if iface != "lo" and stat.isup:
                    return True
        except Exception:
            pass
        return False


def get_system_health() -> SystemHealth:
    """Collect read-only system health metrics."""
    os_name = get_os_release_name()
    kernel = platform.release()
    arch = platform.machine()
    hostname = socket.gethostname()

    # CPU metrics (interval=None for instantaneous non-blocking sample)
    cpu_count = psutil.cpu_count(logical=True) or 1
    cpu_pct = psutil.cpu_percent(interval=None)

    # RAM metrics
    vm = psutil.virtual_memory()
    ram_total = round(vm.total / (1024**3), 2)
    ram_used = round(vm.used / (1024**3), 2)
    ram_free = round(vm.available / (1024**3), 2)
    ram_pct = vm.percent

    # Disk metrics (root filesystem)
    try:
        disk = psutil.disk_usage("/")
        disk_total = round(disk.total / (1024**3), 1)
        disk_free = round(disk.free / (1024**3), 1)
        disk_pct = disk.percent
    except Exception:
        disk_total, disk_free, disk_pct = 0.0, 0.0, 0.0

    # Battery metrics
    batt_pct: Optional[float] = None
    batt_plugged: Optional[bool] = None
    batt_str = "No battery detected (Desktop/AC)"
    try:
        battery = psutil.sensors_battery()
        if battery is not None:
            batt_pct = round(battery.percent, 1)
            batt_plugged = battery.power_plugged
            plugged_desc = "Plugged in" if battery.power_plugged else "On battery"
            batt_str = f"{batt_pct}% ({plugged_desc})"
    except Exception:
        pass

    net_conn = check_network_connectivity()

    return SystemHealth(
        os_name=os_name,
        kernel_release=kernel,
        architecture=arch,
        hostname=hostname,
        cpu_count=cpu_count,
        cpu_percent=cpu_pct,
        ram_total_gb=ram_total,
        ram_used_gb=ram_used,
        ram_free_gb=ram_free,
        ram_percent=ram_pct,
        disk_total_gb=disk_total,
        disk_free_gb=disk_free,
        disk_percent=disk_pct,
        battery_percent=batt_pct,
        battery_plugged=batt_plugged,
        battery_status_str=batt_str,
        network_connected=net_conn,
    )


def get_top_processes(limit: int = 5, sort_by: str = "cpu") -> List[Dict[str, Any]]:
    """Return sanitized summary of top active processes.

    Strict security controls:
    - Never exposes command line arguments (may contain tokens/passwords).
    - Never exposes environment variables.
    - Read-only attribute access only.
    """
    limit = max(1, min(15, limit))
    procs: List[Dict[str, Any]] = []

    for p in psutil.process_iter(attrs=["pid", "name", "username", "cpu_percent", "memory_percent", "status"]):
        try:
            info = p.info
            # Exclude kernel threads and idle procs without names
            if not info.get("name"):
                continue
            procs.append({
                "pid": info["pid"],
                "name": info["name"][:32],
                "user": info.get("username") or "user",
                "cpu_percent": round(info.get("cpu_percent") or 0.0, 1),
                "memory_percent": round(info.get("memory_percent") or 0.0, 1),
                "status": info.get("status") or "running",
            })
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue

    sort_key = "memory_percent" if sort_by.lower() in ("mem", "memory", "ram") else "cpu_percent"
    procs.sort(key=lambda x: x[sort_key], reverse=True)
    return procs[:limit]


def format_system_summary() -> str:
    """Format system metrics into a compact, single-line summary for prompt context."""
    h = get_system_health()
    net = "Online" if h.network_connected else "Offline"
    return (
        f"System State: {h.os_name} ({h.architecture}), "
        f"CPU: {h.cpu_percent}% ({h.cpu_count} cores), "
        f"RAM: {h.ram_used_gb}/{h.ram_total_gb} GB ({h.ram_percent}%), "
        f"Disk: {h.disk_free_gb} GB free ({h.disk_percent}% used), "
        f"Battery: {h.battery_status_str}, Network: {net}."
    )


__all__ = [
    "SystemHealth",
    "check_network_connectivity",
    "format_system_summary",
    "get_os_release_name",
    "get_system_health",
    "get_top_processes",
]
