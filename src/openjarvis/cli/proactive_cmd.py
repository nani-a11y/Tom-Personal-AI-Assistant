"""Lazy-loaded CLI commands for Tom's predictive assistance (Phase 11)."""

from __future__ import annotations

import json
import sys

import click


def _make_service():
    from openjarvis.proactive.service import PredictiveAssistanceService

    return PredictiveAssistanceService()


def _handle_error(exc: Exception) -> None:
    click.echo(f"Error: {exc}", err=True)
    sys.exit(1)


@click.group(help="Deterministic, explainable local predictive assistance.")
def proactive() -> None:
    """Inspect enabled local sources and explainable proactive suggestions."""


@proactive.command("status", help="Show enabled sources and quiet-hours status.")
@click.option("--json", "as_json", is_flag=True, help="Output JSON status.")
def status_cmd(as_json: bool) -> None:
    try:
        svc = _make_service()
        st = svc.status()
    except Exception as exc:
        _handle_error(exc)
        return

    payload = {
        "enabled": st.enabled,
        "enabled_sources": list(st.enabled_sources),
        "quiet_hours_active": st.quiet_hours_active,
        "autonomous_execution_enabled": st.autonomous_execution_enabled,
        "config": st.config,
    }
    if as_json:
        click.echo(json.dumps(payload, indent=2))
        return
    click.echo(f"Enabled:              {'yes' if st.enabled else 'no'}")
    click.echo(f"Sources:              {', '.join(st.enabled_sources) or 'none'}")
    click.echo(f"Quiet hours active:   {'yes' if st.quiet_hours_active else 'no'}")
    click.echo("Autonomous execution: disabled (suggestions require user action)")


@proactive.command("suggestions", help="Show explainable suggestions from local data.")
@click.option("--json", "as_json", is_flag=True, help="Output JSON suggestions.")
def suggestions_cmd(as_json: bool) -> None:
    try:
        svc = _make_service()
        items = svc.generate_suggestions()
    except Exception as exc:
        _handle_error(exc)
        return

    if as_json:
        click.echo(json.dumps([s.to_dict() for s in items], indent=2))
        return
    if not items:
        click.echo("No proactive suggestions at this time.")
        return
    for s in items:
        click.echo(
            f"- [{s.kind} | {s.fact_vs_prediction} | {s.confidence}] "
            f"{s.title}: {s.summary}"
        )


__all__ = ["proactive"]
