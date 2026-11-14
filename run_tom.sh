#!/usr/bin/env bash
# Tom Local Voice Assistant Launcher
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}"

# 1. Verify virtual environment
if [[ ! -f "${SCRIPT_DIR}/.venv/bin/activate" ]]; then
    echo -e "\033[0;31mError: Python virtual environment (.venv) not found in ${SCRIPT_DIR}.\033[0m" >&2
    exit 1
fi

source "${SCRIPT_DIR}/.venv/bin/activate"

# 2. Environment configuration
export OPENJARVIS_CONFIG="${SCRIPT_DIR}/configs/openjarvis/config.toml"
export PYTHONPATH="${SCRIPT_DIR}/src"

# 3. Handle service and lifecycle subcommands
case "${1:-}" in
    start)
        shift || true
        exec python -c "import sys; from openjarvis.desktop.service import start_tom_daemon; ok, msg, pid = start_tom_daemon(extra_args=sys.argv[1:]); print(msg); exit(0 if ok else 1)" "$@"
        ;;
    stop)
        exec python -c "from openjarvis.desktop.service import stop_tom_daemon; ok, msg = stop_tom_daemon(); print(msg); exit(0 if ok else 1)"
        ;;
    restart)
        shift || true
        exec python -c "import sys; from openjarvis.desktop.service import restart_tom_daemon; ok, msg, pid = restart_tom_daemon(extra_args=sys.argv[1:]); print(msg); exit(0 if ok else 1)" "$@"
        ;;
    status)
        exec python -c "from openjarvis.desktop.service import print_tom_status; print_tom_status()"
        ;;
    install-desktop)
        exec python -c "from openjarvis.desktop.service import install_desktop_entry; p = install_desktop_entry(); print(f'Successfully installed FreeDesktop launcher: {p}')"
        ;;
    uninstall-desktop)
        exec python -c "from openjarvis.desktop.service import uninstall_desktop_entry; ok = uninstall_desktop_entry(); print('Desktop launcher removed.' if ok else 'Desktop launcher was not found.')"
        ;;
    install-service)
        exec python -c "from openjarvis.desktop.service import install_systemd_service; p = install_systemd_service(); print(f'Successfully installed systemd user service: {p}'); print('\nOpt-in Autostart Setup:'); print('To enable automatic startup at GNOME login, run:'); print('  systemctl --user enable tom-assistant.service'); print('To start the service now, run:'); print('  systemctl --user start tom-assistant.service')"
        ;;
    uninstall-service)
        exec python -c "from openjarvis.desktop.service import uninstall_systemd_service; ok = uninstall_systemd_service(); print('systemd user service uninstalled.' if ok else 'systemd user service was not installed.')"
        ;;
esac

# 4. Parse command line flags
QUIET=0
TEXT_MODE=0
HELP_MODE=0
HAS_WAKE=0
HAS_DAEMON=0
FORWARD_ARGS=()

for arg in "$@"; do
    case "$arg" in
        --quiet|-q)
            QUIET=1
            FORWARD_ARGS+=("$arg")
            ;;
        --text)
            TEXT_MODE=1
            ;;
        --help|-h)
            HELP_MODE=1
            FORWARD_ARGS+=("$arg")
            ;;
        --wake|--overlay)
            HAS_WAKE=1
            FORWARD_ARGS+=("$arg")
            ;;
        --daemon|-d)
            HAS_DAEMON=1
            FORWARD_ARGS+=("$arg")
            ;;
        *)
            FORWARD_ARGS+=("$arg")
            ;;
    esac
done

# 3. Check Ollama server status (suppressed if quiet or asking for help)
if [[ "$HELP_MODE" -eq 0 ]]; then
    if ! curl -s -f --max-time 1 "http://localhost:11434/api/tags" >/dev/null 2>&1; then
        if [[ "$QUIET" -eq 0 ]]; then
            echo -e "\033[0;33mWarning: Local Ollama server does not appear to be running at http://localhost:11434.\033[0m" >&2
            echo -e "\033[0;33mPlease ensure Ollama is active ('ollama serve') before chatting.\033[0m\n" >&2
        fi
    fi
fi

# 4. Environment configuration
export OPENJARVIS_CONFIG="${SCRIPT_DIR}/configs/openjarvis/config.toml"
export PYTHONPATH="${SCRIPT_DIR}/src"

# 5. Build command line arguments
if [[ "$HELP_MODE" -eq 1 ]]; then
    exec python -m openjarvis.cli chat "${FORWARD_ARGS[@]}"
fi

CMD_ARGS=("--skip-runtime-panel")

# Default to wake mode if running as daemon without explicit mode
if [[ "$HAS_DAEMON" -eq 1 && "$HAS_WAKE" -eq 0 && "$TEXT_MODE" -eq 0 ]]; then
    CMD_ARGS+=("--wake")
fi

# Preserve voice mode by default unless text mode is requested
if [[ "$TEXT_MODE" -eq 0 ]]; then
    CMD_ARGS+=("--voice")
fi

CMD_ARGS+=("${FORWARD_ARGS[@]}")

# 6. Launch Tom assistant
exec python -m openjarvis.cli chat "${CMD_ARGS[@]}"
