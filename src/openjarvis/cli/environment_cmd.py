"""Lazy-loaded CLI commands for Tom's smart environment subsystem (Phase 11)."""

from __future__ import annotations

import json
import sys

import click


def _make_service():
    from openjarvis.environment.service import EnvironmentService

    return EnvironmentService()


def _handle_error(exc: Exception) -> None:
    click.echo(f"Error: {exc}", err=True)
    sys.exit(1)


@click.group(help="Local smart environment discovery and authorized device control.")
def environment() -> None:
    """Inspect local smart-home providers and execute authorized actions."""


@environment.command("status", help="Show smart environment provider readiness.")
@click.option("--json", "as_json", is_flag=True, help="Output JSON status.")
def status_cmd(as_json: bool) -> None:
    try:
        svc = _make_service()
        providers = svc.list_providers()
        payload = {
            "provider_count": len(providers),
            "providers": providers,
            "cloud_fallback": False,
        }
    except Exception as exc:
        _handle_error(exc)
        return

    if as_json:
        click.echo(json.dumps(payload, indent=2))
        return
    click.echo(f"Providers:       {len(providers)}")
    click.echo("Cloud fallback:  disabled")
    for p in providers:
        pid = p.get("provider_id", "unknown")
        tag = " [MOCK]" if "mock" in str(pid).lower() else ""
        click.echo(f"- {pid}{tag}: {p.get('provider_name', '')}")


@environment.command("devices", help="List discovered local smart devices (read-only).")
@click.option("--json", "as_json", is_flag=True, help="Output JSON device list.")
def devices_cmd(as_json: bool) -> None:
    try:
        svc = _make_service()
        providers = svc.list_providers()
        devs = svc.list_devices()
    except Exception as exc:
        _handle_error(exc)
        return

    provider_ids = {str(p.get("provider_id", "")) for p in providers}
    is_mock_only = bool(provider_ids) and all(
        "mock" in pid.lower() for pid in provider_ids
    )

    if as_json:
        click.echo(
            json.dumps(
                [
                    {
                        "device_id": d.device_id,
                        "name": d.name,
                        "category": str(getattr(d.category, "value", d.category)),
                        "availability": str(
                            getattr(d.availability, "value", d.availability)
                        ),
                        "mock": is_mock_only
                        or "mock" in str(getattr(d, "provider_id", "")).lower(),
                    }
                    for d in devs
                ],
                indent=2,
            )
        )
        return
    if not devs:
        click.echo("No smart devices discovered.")
        return
    if is_mock_only:
        click.echo(
            "Note: Using mock_provider (simulated devices). "
            "Set OPENJARVIS_ENVIRONMENT_PROVIDER for a real local backend."
        )
    for d in devs:
        avail = getattr(d.availability, "value", d.availability)
        mock_flag = (
            " [MOCK]"
            if (is_mock_only or "mock" in str(getattr(d, "provider_id", "")).lower())
            else ""
        )
        click.echo(f"- {d.device_id}: {d.name} ({avail}){mock_flag}")


@environment.command("inspect", help="Inspect one discovered device (read-only).")
@click.argument("device_id", type=str)
@click.option("--json", "as_json", is_flag=True, help="Output JSON device details.")
def inspect_cmd(device_id: str, as_json: bool) -> None:
    try:
        svc = _make_service()
        dev = svc.get_device(device_id)
    except Exception as exc:
        _handle_error(exc)
        return

    data = {
        "device_id": dev.device_id,
        "name": dev.name,
        "category": str(getattr(dev.category, "value", dev.category)),
        "availability": str(getattr(dev.availability, "value", dev.availability)),
        "capabilities": [
            str(getattr(c, "value", c)) for c in getattr(dev, "capabilities", [])
        ],
    }
    if as_json:
        click.echo(json.dumps(data, indent=2))
        return
    click.echo(f"Device:       {data['device_id']} ({data['name']})")
    click.echo(f"Category:     {data['category']}")
    click.echo(f"Availability: {data['availability']}")
    click.echo(f"Capabilities: {', '.join(data['capabilities']) or 'none'}")


@environment.command(
    "action",
    help="Execute a reversible device action (interactive TTY confirmation required).",
)
@click.argument("device_id", type=str)
@click.argument("action_name", type=str)
def action_cmd(device_id: str, action_name: str) -> None:
    """Strictly requires interactive TTY confirmation; fails closed otherwise."""
    if not (hasattr(sys.stdin, "isatty") and sys.stdin.isatty()):
        _handle_error(
            PermissionError(
                "Interactive TTY confirmation is required for smart-device actions. "
                "Non-interactive execution is denied."
            )
        )
        return
    try:
        from openjarvis.environment.models import DeviceActionRequest, DeviceActionType

        svc = _make_service()
        act_type = DeviceActionType(action_name.strip().lower())
        req = DeviceActionRequest(
            device_id=device_id,
            action_type=act_type,
        )
        pm = svc.auth_gate.permission_manager
        confirm_cb = pm.create_cli_confirmation_callback()
        pending_id = svc.auth_gate.register_action(req)
        tok = confirm_cb(
            f"Execute '{act_type.value}' on device '{device_id}'",
            action_id=pending_id,
        )
        if not tok or isinstance(tok, bool):
            raise PermissionError("Device action authorization was not granted.")
        res = svc.execute_device_action(
            device_id=device_id,
            action=act_type.value,
            auth_token=tok,
            action_id=pending_id,
        )
    except Exception as exc:
        _handle_error(exc)
        return
    status_label = "executed" if res.success else "failed"
    detail = res.message or res.error or ""
    suffix = f" ({detail})" if detail else ""
    click.echo(f"Status: {status_label}{suffix}")


__all__ = ["environment"]
