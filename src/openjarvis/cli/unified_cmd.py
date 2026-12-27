"""Lazy-loaded CLI commands for Tom's unified request lifecycle (Phase 4)."""

from __future__ import annotations

import json
import sys

import click


def _handle_error(exc: Exception) -> None:
    import re

    msg = re.sub(r"(?:/home/[^/\s'\"]+|/Users/[^/\s'\"]+)", "<user_home>", str(exc))
    try:
        from openjarvis.security.credential_stripper import CredentialStripper

        msg = CredentialStripper().strip(msg)
    except Exception:
        pass
    click.echo(f"Error: {msg}", err=True)
    sys.exit(1)


@click.group(
    help="Tom Unified Integration & Assurance — single request lifecycle inspection."
)
def unified() -> None:
    """Inspect unified capability registry and trace read-only request execution."""


@unified.command("status", help="Show live unified capability registry status.")
@click.option("--json", "as_json", is_flag=True, help="Output JSON registry snapshot.")
def status_cmd(as_json: bool) -> None:
    from openjarvis.orchestration.unified_pipeline import build_default_registry

    try:
        snap = build_default_registry().snapshot()
    except Exception as exc:
        _handle_error(exc)
        return
    if as_json:
        click.echo(json.dumps(snap, indent=2))
        return
    for item in snap:
        avail = "available" if item["available"] else "unavailable"
        handler = "wired" if item["has_handler"] else "no-handler"
        disabled = " [DISABLED]" if item["execution_disabled"] else ""
        click.echo(
            f"- {item['capability_id']} ({item['category']}): "
            f"{avail}, {handler}{disabled}"
        )


@unified.command("run", help="Run a text/voice request through the unified lifecycle.")
@click.argument("text", type=str)
@click.option(
    "--modality",
    type=click.Choice(["text", "voice"]),
    default="text",
    show_default=True,
)
@click.option("--json", "as_json", is_flag=True, help="Output JSON response.")
def run_cmd(text: str, modality: str, as_json: bool) -> None:
    from openjarvis.orchestration.unified_pipeline import (
        TomUnifiedPipeline,
        UnifiedRequest,
    )

    try:
        resp = TomUnifiedPipeline().handle(
            UnifiedRequest(text=text, modality=modality, authorization_granted=False)
        )
    except Exception as exc:
        _handle_error(exc)
        return

    if as_json:
        click.echo(json.dumps(resp.to_dict(), indent=2))
        return
    click.echo(f"Outcome:     {resp.outcome.value}")
    click.echo(f"Intent:      {resp.intent}")
    click.echo(f"Capability:  {resp.capability_id or 'none'}")
    click.echo(f"Local only:  {'yes' if resp.local_only else 'no'}")
    click.echo(f"Message:     {resp.message}")
    click.echo(f"Latency:     {resp.latency_ms:.3f} ms")


__all__ = ["unified"]
