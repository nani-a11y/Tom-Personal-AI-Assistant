"""Desktop Packaging & Autostart Management for Tom Voice Assistant.

Provides unprivileged FreeDesktop `.desktop` launchers, systemd user service
management, process instance tracking, duplicate launch prevention, and daemon lifecycle controls.
"""

from __future__ import annotations

import logging
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Optional, Tuple

from openjarvis.core.config import DEFAULT_CONFIG_DIR
from openjarvis.core.utils import process_alive, terminate_process
from openjarvis.security.root_check import ensure_non_root

logger = logging.getLogger(__name__)

# Default absolute paths for canonical project installation
DEFAULT_PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_VENV_PYTHON = DEFAULT_PROJECT_ROOT / ".venv" / "bin" / "python"
DEFAULT_LAUNCHER_SCRIPT = DEFAULT_PROJECT_ROOT / "run_tom.sh"

TOM_VOICE_PID_FILE = DEFAULT_CONFIG_DIR / "tom_voice.pid"
TOM_VOICE_LOG_FILE = DEFAULT_CONFIG_DIR / "tom_voice.log"

USER_APPLICATIONS_DIR = Path.home() / ".local" / "share" / "applications"
USER_SYSTEMD_DIR = Path.home() / ".config" / "systemd" / "user"

DESKTOP_ENTRY_FILENAME = "tom-assistant.desktop"
SYSTEMD_SERVICE_FILENAME = "tom-assistant.service"


def get_running_tom_pid(pid_file: Optional[Path] = None) -> Optional[int]:
    """Return the PID of the currently active Tom voice daemon, or None.

    Automatically detects and unlinks stale PID files if the process is no
    longer running or is a defunct zombie.
    """
    path = Path(pid_file or TOM_VOICE_PID_FILE)
    if not path.exists():
        return None

    try:
        raw_text = path.read_text(encoding="utf-8").strip()
        if not raw_text:
            path.unlink(missing_ok=True)
            return None
        pid = int(raw_text)
    except (ValueError, OSError) as exc:
        logger.debug("Invalid or unreadable PID file '%s': %s (cleaning up)", path, exc)
        try:
            path.unlink(missing_ok=True)
        except OSError:
            pass
        return None

    if not process_alive(pid):
        logger.info(
            "Found stale Tom voice PID file (%s with PID %d); cleaning up.", path, pid
        )
        try:
            path.unlink(missing_ok=True)
        except OSError:
            pass
        return None

    return pid


def is_tom_running(pid_file: Optional[Path] = None) -> bool:
    """Return True if a Tom voice daemon instance is currently active."""
    return get_running_tom_pid(pid_file=pid_file) is not None


def generate_desktop_entry(
    project_root: Optional[Path] = None,
    launcher_script: Optional[Path] = None,
    icon_name: str = "audio-input-microphone",
    extra_exec_args: str = "--wake --overlay",
) -> str:
    """Generate a FreeDesktop compliant `.desktop` launcher string.

    Uses absolute paths to the launcher script and working directory.
    Configures `X-GNOME-Autostart-enabled=false` to ensure autostart remains strictly opt-in.
    """
    root = Path(project_root or DEFAULT_PROJECT_ROOT).resolve()
    launcher = Path(launcher_script or (root / "run_tom.sh")).resolve()

    return f"""[Desktop Entry]
Type=Application
Version=1.5
Name=Tom Personal AI Assistant
GenericName=AI Voice Assistant
Comment=Local Hands-Free AI Voice Assistant with Floating Overlay
Icon={icon_name}
Exec={launcher} {extra_exec_args}
Path={root}
Terminal=false
Categories=AudioVideo;Audio;
Keywords=tom;jarvis;voice;assistant;ai;speech;overlay;
StartupNotify=false
X-GNOME-Autostart-enabled=false
"""


def generate_systemd_service(
    project_root: Optional[Path] = None,
    launcher_script: Optional[Path] = None,
    extra_exec_args: str = "--wake --overlay --quiet",
) -> str:
    """Generate an unprivileged systemd user service definition string.

    Binds to `graphical-session.target` to inherit Wayland/display session environment
    and sets explicit environment variables and working directory.
    """
    root = Path(project_root or DEFAULT_PROJECT_ROOT).resolve()
    launcher = Path(launcher_script or (root / "run_tom.sh")).resolve()
    py_path = root / "src"
    cfg_path = root / "configs" / "openjarvis" / "config.toml"

    return f"""[Unit]
Description=Tom Personal AI Assistant (Hands-Free Wake + Overlay)
Documentation=https://github.com/nani-a11y/Tom-Personal-AI-Assistant
After=graphical-session.target sound.target pipewire.service wireplumber.service
PartOf=graphical-session.target

[Service]
Type=exec
WorkingDirectory={root}
Environment=PYTHONUNBUFFERED=1
Environment=PYTHONPATH={py_path}
Environment=OPENJARVIS_CONFIG={cfg_path}
Environment=QT_QPA_PLATFORM=wayland;xcb
ExecStart={launcher} {extra_exec_args}
Restart=on-failure
RestartSec=3s
TimeoutStopSec=10s
KillMode=mixed

[Install]
WantedBy=graphical-session.target
"""


def validate_desktop_entry(content: str) -> Tuple[bool, str]:
    """Validate desktop entry content using `desktop-file-validate` if available."""
    validator = shutil.which("desktop-file-validate")
    if not validator:
        # Fallback syntactic checks
        required_keys = ["[Desktop Entry]", "Type=Application", "Name=", "Exec="]
        for req in required_keys:
            if req not in content:
                return False, f"Missing required key '{req}' in desktop entry."
        return True, "Basic syntax check passed (desktop-file-validate not installed)."

    with tempfile.NamedTemporaryFile("w", suffix=".desktop", delete=False) as tf:
        tf.write(content)
        tf_path = Path(tf.name)

    try:
        res = subprocess.run(
            [validator, str(tf_path)],
            capture_output=True,
            text=True,
            check=False,
            timeout=10,
        )
        if res.returncode == 0:
            return True, "desktop-file-validate: OK"
        return False, res.stderr or res.stdout
    finally:
        tf_path.unlink(missing_ok=True)


def validate_systemd_service(content: str) -> Tuple[bool, str]:
    """Validate systemd service content using `systemd-analyze verify` if available."""
    analyzer = shutil.which("systemd-analyze")
    if not analyzer:
        required_sections = ["[Unit]", "[Service]", "[Install]", "ExecStart="]
        for req in required_sections:
            if req not in content:
                return False, f"Missing required section '{req}' in systemd service."
        return True, "Basic syntax check passed (systemd-analyze not installed)."

    with tempfile.NamedTemporaryFile("w", suffix=".service", delete=False) as tf:
        tf.write(content)
        tf_path = Path(tf.name)

    try:
        res = subprocess.run(
            [analyzer, "verify", "--user", str(tf_path)],
            capture_output=True,
            text=True,
            check=False,
            timeout=10,
        )
        if res.returncode == 0:
            return True, "systemd-analyze verify: OK"
        # If exit code != 0, return warning or error
        return False, res.stderr or res.stdout
    finally:
        tf_path.unlink(missing_ok=True)


def install_desktop_entry(
    project_root: Optional[Path] = None,
    launcher_script: Optional[Path] = None,
    target_dir: Optional[Path] = None,
    icon_name: str = "audio-input-microphone",
    extra_exec_args: str = "--wake --overlay",
) -> Path:
    """Install the `.desktop` launcher file into user applications directory."""
    ensure_non_root(context="Desktop Entry Installation")
    dest_dir = Path(target_dir or USER_APPLICATIONS_DIR).resolve()
    dest_dir.mkdir(parents=True, exist_ok=True)

    content = generate_desktop_entry(
        project_root=project_root,
        launcher_script=launcher_script,
        icon_name=icon_name,
        extra_exec_args=extra_exec_args,
    )

    valid, msg = validate_desktop_entry(content)
    if not valid:
        raise ValueError(f"Generated desktop entry is invalid: {msg}")

    dest_path = dest_dir / DESKTOP_ENTRY_FILENAME
    dest_path.write_text(content, encoding="utf-8")
    dest_path.chmod(0o644)
    logger.info("Installed FreeDesktop launcher to '%s'.", dest_path)
    return dest_path


def uninstall_desktop_entry(target_dir: Optional[Path] = None) -> bool:
    """Remove the `.desktop` launcher file from user applications directory."""
    ensure_non_root(context="Desktop Entry Uninstallation")
    dest_dir = Path(target_dir or USER_APPLICATIONS_DIR).resolve()
    dest_path = dest_dir / DESKTOP_ENTRY_FILENAME
    if dest_path.exists():
        dest_path.unlink()
        logger.info("Uninstalled FreeDesktop launcher '%s'.", dest_path)
        return True
    return False


def install_systemd_service(
    project_root: Optional[Path] = None,
    launcher_script: Optional[Path] = None,
    target_dir: Optional[Path] = None,
    extra_exec_args: str = "--wake --overlay --quiet",
) -> Path:
    """Install the unprivileged systemd user service unit into `~/.config/systemd/user/`.

    Opt-In Policy: This function installs the service file and calls `daemon-reload`,
    but STRICTLY DOES NOT enable or start the service automatically.
    """
    ensure_non_root(context="systemd Service Installation")
    dest_dir = Path(target_dir or USER_SYSTEMD_DIR).resolve()
    dest_dir.mkdir(parents=True, exist_ok=True)

    content = generate_systemd_service(
        project_root=project_root,
        launcher_script=launcher_script,
        extra_exec_args=extra_exec_args,
    )

    valid, msg = validate_systemd_service(content)
    if not valid:
        logger.warning("Systemd unit verification notice: %s", msg)

    dest_path = dest_dir / SYSTEMD_SERVICE_FILENAME
    dest_path.write_text(content, encoding="utf-8")
    dest_path.chmod(0o644)

    # Reload systemd user daemon if systemctl is available
    if shutil.which("systemctl"):
        try:
            subprocess.run(
                ["systemctl", "--user", "daemon-reload"],
                capture_output=True,
                check=False,
                timeout=10,
            )
        except Exception as exc:
            logger.debug("Could not reload systemd user daemon: %s", exc)

    logger.info("Installed systemd user service to '%s'.", dest_path)
    return dest_path


def uninstall_systemd_service(target_dir: Optional[Path] = None) -> bool:
    """Stop, disable, and remove the unprivileged systemd user service."""
    ensure_non_root(context="systemd Service Uninstallation")
    dest_dir = Path(target_dir or USER_SYSTEMD_DIR).resolve()
    dest_path = dest_dir / SYSTEMD_SERVICE_FILENAME

    # Stop and disable if systemctl is available
    if shutil.which("systemctl"):
        try:
            subprocess.run(
                ["systemctl", "--user", "stop", SYSTEMD_SERVICE_FILENAME],
                capture_output=True,
                check=False,
                timeout=10,
            )
            subprocess.run(
                ["systemctl", "--user", "disable", SYSTEMD_SERVICE_FILENAME],
                capture_output=True,
                check=False,
                timeout=10,
            )
        except Exception:
            pass

    removed = False
    if dest_path.exists():
        dest_path.unlink()
        removed = True

    if shutil.which("systemctl"):
        try:
            subprocess.run(
                ["systemctl", "--user", "daemon-reload"],
                capture_output=True,
                check=False,
                timeout=10,
            )
        except Exception:
            pass

    return removed


def start_tom_daemon(
    project_root: Optional[Path] = None,
    venv_python: Optional[Path] = None,
    extra_args: Optional[list[str]] = None,
    pid_file: Optional[Path] = None,
    log_file: Optional[Path] = None,
) -> Tuple[bool, str, Optional[int]]:
    """Start Tom hands-free wake daemon in the background with duplicate prevention."""
    ensure_non_root(context="Tom Daemon Launch")

    pid_path = Path(pid_file or TOM_VOICE_PID_FILE).resolve()
    log_path = Path(log_file or TOM_VOICE_LOG_FILE).resolve()

    # 1. Prevent duplicate instances & clean up stale PID files
    running_pid = get_running_tom_pid(pid_file=pid_path)
    if running_pid is not None:
        msg = f"Tom voice assistant is already running (PID {running_pid}). Duplicate instance prevented."
        logger.warning(msg)
        return False, msg, running_pid

    root = Path(project_root or DEFAULT_PROJECT_ROOT).resolve()
    py_exec = Path(venv_python or DEFAULT_VENV_PYTHON).resolve()

    if not py_exec.exists():
        msg = f"Python virtual environment executable not found: {py_exec}"
        logger.error(msg)
        return False, msg, None

    pid_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.parent.mkdir(parents=True, exist_ok=True)

    child_cmd = [
        str(py_exec),
        "-m",
        "openjarvis.cli",
        "chat",
        "--wake",
        "--overlay",
        "--quiet",
        "--skip-runtime-panel",
    ]
    if extra_args:
        child_cmd.extend(extra_args)

    spawn_kwargs: dict = {}
    if sys.platform == "win32":
        spawn_kwargs["creationflags"] = (
            subprocess.CREATE_NO_WINDOW | subprocess.CREATE_NEW_PROCESS_GROUP
        )
    else:
        spawn_kwargs["start_new_session"] = True

    env = os.environ.copy()
    env["_OPENJARVIS_DAEMON_CHILD"] = "1"
    env["PYTHONPATH"] = str(root / "src")
    env["OPENJARVIS_CONFIG"] = str(root / "configs" / "openjarvis" / "config.toml")

    with open(log_path, "a", encoding="utf-8") as log_fh:
        proc = subprocess.Popen(
            child_cmd,
            stdout=log_fh,
            stderr=log_fh,
            stdin=subprocess.DEVNULL,
            cwd=str(root),
            env=env,
            **spawn_kwargs,
        )

    try:
        pid_path.write_text(str(proc.pid), encoding="utf-8")
    except Exception as exc:
        logger.warning("Could not record daemon PID in '%s': %s", pid_path, exc)

    msg = f"Tom voice assistant daemon started (PID {proc.pid}). Logs: {log_path}"
    logger.info(msg)
    return True, msg, proc.pid


def stop_tom_daemon(
    pid_file: Optional[Path] = None,
    timeout: float = 5.0,
) -> Tuple[bool, str]:
    """Gracefully stop the running Tom voice daemon."""
    ensure_non_root(context="Tom Daemon Stop")

    pid_path = Path(pid_file or TOM_VOICE_PID_FILE).resolve()
    running_pid = get_running_tom_pid(pid_file=pid_path)

    if running_pid is None:
        msg = "Tom voice assistant is not currently running."
        return False, msg

    terminate_process(running_pid, grace_seconds=timeout)
    pid_path.unlink(missing_ok=True)
    msg = f"Tom voice assistant (PID {running_pid}) stopped successfully."
    logger.info(msg)
    return True, msg


def restart_tom_daemon(
    project_root: Optional[Path] = None,
    venv_python: Optional[Path] = None,
    extra_args: Optional[list[str]] = None,
    pid_file: Optional[Path] = None,
    log_file: Optional[Path] = None,
    timeout: float = 5.0,
) -> Tuple[bool, str, Optional[int]]:
    """Restart the running Tom voice daemon."""
    ensure_non_root(context="Tom Daemon Restart")

    stop_tom_daemon(pid_file=pid_file, timeout=timeout)
    time.sleep(0.3)
    return start_tom_daemon(
        project_root=project_root,
        venv_python=venv_python,
        extra_args=extra_args,
        pid_file=pid_file,
        log_file=log_file,
    )


def get_tom_status(
    project_root: Optional[Path] = None,
    pid_file: Optional[Path] = None,
    log_file: Optional[Path] = None,
    desktop_dir: Optional[Path] = None,
    systemd_dir: Optional[Path] = None,
) -> dict[str, Any]:
    """Gather diagnostic status regarding Tom's process and service integration."""
    pid_path = Path(pid_file or TOM_VOICE_PID_FILE).resolve()
    log_path = Path(log_file or TOM_VOICE_LOG_FILE).resolve()
    d_dir = Path(desktop_dir or USER_APPLICATIONS_DIR).resolve()
    s_dir = Path(systemd_dir or USER_SYSTEMD_DIR).resolve()

    running_pid = get_running_tom_pid(pid_file=pid_path)
    d_file = d_dir / DESKTOP_ENTRY_FILENAME
    s_file = s_dir / SYSTEMD_SERVICE_FILENAME

    systemd_active = False
    systemd_enabled = False
    if shutil.which("systemctl") and s_file.exists():
        try:
            r_act = subprocess.run(
                ["systemctl", "--user", "is-active", SYSTEMD_SERVICE_FILENAME],
                capture_output=True,
                text=True,
                check=False,
                timeout=10,
            )
            systemd_active = r_act.stdout.strip() == "active"
            r_en = subprocess.run(
                ["systemctl", "--user", "is-enabled", SYSTEMD_SERVICE_FILENAME],
                capture_output=True,
                text=True,
                check=False,
                timeout=10,
            )
            systemd_enabled = r_en.stdout.strip() == "enabled"
        except Exception:
            pass

    return {
        "running": running_pid is not None,
        "pid": running_pid,
        "pid_file": str(pid_path),
        "log_file": str(log_path),
        "desktop_launcher_installed": d_file.exists(),
        "desktop_launcher_path": str(d_file),
        "systemd_service_installed": s_file.exists(),
        "systemd_service_path": str(s_file),
        "systemd_service_active": systemd_active,
        "systemd_service_enabled": systemd_enabled,
    }


def print_tom_status(project_root: Optional[Path] = None) -> None:
    """Print formatted status information to standard output."""
    status = get_tom_status(project_root=project_root)

    print("=" * 60)
    print("Tom Personal AI Assistant - Desktop & Service Status")
    print("=" * 60)
    if status["running"]:
        print(f"Status:            RUNNING (PID {status['pid']})")
    else:
        print("Status:            STOPPED")

    print(f"PID File:          {status['pid_file']}")
    print(f"Log File:          {status['log_file']}")
    print("-" * 60)
    d_state = "INSTALLED" if status["desktop_launcher_installed"] else "NOT INSTALLED"
    print(f"Desktop Launcher:  {d_state} ({status['desktop_launcher_path']})")

    s_state = "INSTALLED" if status["systemd_service_installed"] else "NOT INSTALLED"
    if status["systemd_service_installed"]:
        s_act = "ACTIVE" if status["systemd_service_active"] else "INACTIVE"
        s_en = (
            "ENABLED (Autostart)"
            if status["systemd_service_enabled"]
            else "DISABLED (Manual)"
        )
        print(f"systemd Service:   {s_state} [{s_act}, {s_en}]")
    else:
        print(f"systemd Service:   {s_state}")
    print("=" * 60)
