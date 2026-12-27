"""CLI commands for Tom's safe, permission-gated local desktop control (Phase 10)."""

from __future__ import annotations

import json
import sys
from typing import Optional

import click


def _make_service():
    from openjarvis.desktop.control_service import DesktopControlService

    return DesktopControlService()


def _handle_error(exc: Exception) -> None:
    click.echo(f"Error: {exc}", err=True)
    sys.exit(1)


def _require_cli_token(svc, action_type, target: str, parameters: dict):
    """Require genuine interactive TTY confirmation before any GUI mutation."""
    if not (hasattr(sys.stdin, "isatty") and sys.stdin.isatty()):
        raise PermissionError(
            "Interactive TTY confirmation is required for desktop control actions. "
            "Non-interactive execution is denied."
        )
    from openjarvis.desktop.models import DesktopActionRequest

    preview = svc.preview_action(action_type, target, parameters)
    pm = svc.auth_gate.permission_manager
    confirm_cb = pm.create_cli_confirmation_callback()
    req = DesktopActionRequest(
        action_type=action_type,
        target=target,
        parameters=parameters,
        is_sensitive=True,
    )
    pending_id = svc.auth_gate.register_action(req)
    token = confirm_cb(preview.summary, action_id=pending_id)
    if not token or isinstance(token, bool):
        raise PermissionError("Desktop action authorization was not granted.")
    return token


@click.group(help="Safe, permission-gated local desktop control (Phase 10).")
def desktop() -> None:
    """Inspect windows and run consent-gated local desktop actions."""


@desktop.command("status", help="Show local desktop control readiness and limits.")
@click.option("--json", "as_json", is_flag=True, help="Output JSON status.")
def status_cmd(as_json: bool) -> None:
    try:
        svc = _make_service()
        st = svc.status()
    except Exception as exc:
        _handle_error(exc)
        return

    if as_json:
        click.echo(
            json.dumps(
                {
                    "platform": st.platform,
                    "session_type": st.session_type,
                    "backend_name": st.backend_name,
                    "backend_available": st.backend_available,
                    "supports_native_wayland": st.supports_native_wayland,
                    "window_switching_supported": st.window_switching_supported,
                    "rate_limit_rpm": st.rate_limit_rpm,
                    "max_type_text_chars": st.max_type_text_chars,
                    "limitations": list(st.limitations),
                },
                indent=2,
            )
        )
        return

    click.echo(f"Platform:          {st.platform}")
    click.echo(f"Session type:      {st.session_type}")
    click.echo(
        f"Input backend:     {st.backend_name} "
        f"({'available' if st.backend_available else 'unavailable'})"
    )
    click.echo(f"Native Wayland:    {'yes' if st.supports_native_wayland else 'no'}")
    click.echo(f"Window switching:  {'yes' if st.window_switching_supported else 'no'}")
    click.echo(f"Rate limit:        {st.rate_limit_rpm} ops/min")
    click.echo(f"Max text length:   {st.max_type_text_chars} chars")
    for note in st.limitations:
        click.echo(f"Limitation:        {note}")


@desktop.command("windows", help="List open accessible desktop windows (read-only).")
@click.option("--app", "app_name", default=None, help="Filter by application name.")
@click.option("--json", "as_json", is_flag=True, help="Output JSON window list.")
def windows_cmd(app_name: Optional[str], as_json: bool) -> None:
    try:
        svc = _make_service()
        wins = svc.list_windows(app_name=app_name)
    except Exception as exc:
        _handle_error(exc)
        return

    if as_json:
        click.echo(
            json.dumps(
                [
                    {
                        "app_name": w.app_name,
                        "window_name": w.window_name,
                        "window_name_untrusted": w.window_name_untrusted,
                        "is_active": w.is_active,
                        "is_focused": w.is_focused,
                    }
                    for w in wins
                ],
                indent=2,
            )
        )
        return

    if not wins:
        click.echo("No accessible desktop windows found.")
        return
    for w in wins:
        flags = []
        if w.is_active:
            flags.append("active")
        if w.is_focused:
            flags.append("focused")
        suffix = f" [{', '.join(flags)}]" if flags else ""
        click.echo(f"- {w.app_name}: {w.window_name}{suffix}")


@desktop.command(
    "click",
    help="Click at coordinates on a target window (interactive consent required).",
)
@click.argument("target", type=str)
@click.argument("x", type=int)
@click.argument("y", type=int)
@click.option("--button", default=1, show_default=True, type=int)
@click.option("--double", is_flag=True, help="Perform a double click.")
def click_cmd(target: str, x: int, y: int, button: int, double: bool) -> None:
    try:
        from openjarvis.desktop.models import DesktopActionType

        svc = _make_service()
        params = {
            "sub_type": "double_click" if double else "click",
            "x": x,
            "y": y,
            "button": button,
            "double": double,
        }
        tok = _require_cli_token(svc, DesktopActionType.MOUSE_INPUT, target, params)
        res = svc.click(target, x, y, button=button, double=double, auth_token=tok)
    except Exception as exc:
        _handle_error(exc)
        return
    click.echo(f"Status: {res.status} (backend={res.backend_used})")


@desktop.command(
    "type",
    help="Type text into a target window (interactive consent required).",
)
@click.argument("target", type=str)
@click.argument("text", type=str)
def type_cmd(target: str, text: str) -> None:
    try:
        from openjarvis.desktop.models import DesktopActionType

        svc = _make_service()
        tok = _require_cli_token(
            svc, DesktopActionType.KEYBOARD_INPUT, target, {"text": text}
        )
        res = svc.type_text(target, text, auth_token=tok)
    except Exception as exc:
        _handle_error(exc)
        return
    click.echo(f"Status: {res.status} (backend={res.backend_used})")


@desktop.command(
    "switch-window",
    help="Switch focus to a window (interactive consent required; Wayland-aware).",
)
@click.argument("title", type=str)
@click.option("--app", "app_name", default=None, help="Optional app filter.")
def switch_window_cmd(title: str, app_name: Optional[str]) -> None:
    try:
        from openjarvis.desktop.models import DesktopActionType

        svc = _make_service()
        params = {"operation": "switch_window", "app_name": app_name}
        tok = _require_cli_token(svc, DesktopActionType.WINDOW_INTERACT, title, params)
        res = svc.switch_window(title, app_name=app_name, auth_token=tok)
    except Exception as exc:
        _handle_error(exc)
        return
    click.echo(f"Status: {res.status} (backend={res.backend_used})")


__all__ = ["desktop"]
