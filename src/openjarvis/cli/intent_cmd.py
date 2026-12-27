"""Lazy-loaded CLI commands for Tom Intent Intelligence."""

from __future__ import annotations

import json
import sys

import click


def _handle_error(exc: Exception) -> None:
    click.echo(f"Error: {exc}", err=True)
    sys.exit(1)


@click.group(
    help=(
        "Tom Intent Intelligence — lightweight, non-executing intent routing "
        "and capability recommendation."
    )
)
def intent() -> None:
    """Inspect intent categories and test routing recommendations (read-only)."""


@intent.command("route", help="Recommend a Tom capability without executing it.")
@click.argument("text", type=str)
@click.option("--json", "as_json", is_flag=True, help="Output JSON decision.")
def route_cmd(text: str, as_json: bool) -> None:
    from openjarvis.orchestration.intent_intelligence import TomIntentRouter

    try:
        decision = TomIntentRouter().route(text)
    except Exception as exc:
        _handle_error(exc)
        return

    if as_json:
        click.echo(json.dumps(decision.to_dict(), indent=2))
        return
    click.echo(f"Intent:          {decision.intent.value}")
    click.echo(f"Capability:      {decision.capability_id or 'none'}")
    click.echo(
        f"Score:           {decision.heuristic_score:.3f} "
        f"({decision.score_type}, {decision.confidence_label})"
    )
    click.echo(
        f"Script signal:   {decision.script_signal.script} "
        f"(hint={decision.script_signal.language_hint}, "
        f"multilingual={decision.script_signal.is_multilingual})"
    )
    click.echo(f"Abstained:       {'yes' if decision.abstained else 'no'}")
    if decision.abstention_reason:
        click.echo(f"Reason:          {decision.abstention_reason}")
    click.echo(f"Requires auth:   {'yes' if decision.requires_authorization else 'no'}")
    click.echo(f"Safe to execute: {'yes' if decision.safe_to_execute else 'no'}")
    click.echo(f"Fallback:        {decision.fallback_capability_id or 'none'}")


@intent.command("categories", help="List supported intent categories and availability.")
@click.option("--json", "as_json", is_flag=True, help="Output JSON capability catalog.")
def categories_cmd(as_json: bool) -> None:
    from openjarvis.orchestration.intent_intelligence import TomIntentRouter

    items = TomIntentRouter().list_capabilities()
    if as_json:
        click.echo(json.dumps(items, indent=2))
        return
    for item in items:
        avail = "available" if item["available"] else "unavailable"
        auth = "auth-required" if item["requires_authorization"] else "no-auth"
        click.echo(f"- {item['category']} -> {item['capability_id']} ({avail}, {auth})")


__all__ = ["intent"]
