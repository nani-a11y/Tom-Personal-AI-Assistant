"""Lazy-loaded CLI commands for Tom Cybersecurity Intelligence (Phase 3)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import click


def _handle_error(exc: Exception) -> None:
    click.echo(f"Error: {exc}", err=True)
    sys.exit(1)


@click.group(
    help=(
        "Tom Cybersecurity Intelligence — read-only report analysis, "
        "defensive planning, and security knowledge."
    )
)
def cyber() -> None:
    """Defensive cybersecurity intelligence commands (active execution disabled)."""


@cyber.command("status", help="Show cybersecurity intelligence capability status.")
@click.option("--json", "as_json", is_flag=True, help="Output JSON status.")
def status_cmd(as_json: bool) -> None:
    from openjarvis.security.cyber_intelligence import (
        MAX_FINDINGS,
        MAX_REPORT_BYTES,
        list_security_concepts,
    )

    payload = {
        "mode": "defensive_readonly",
        "active_execution_enabled": False,
        "supported_report_formats": ["sarif_2.1.0", "bandit_json", "generic_json"],
        "max_report_bytes": MAX_REPORT_BYTES,
        "max_findings": MAX_FINDINGS,
        "knowledge_concepts": list_security_concepts(),
        "external_backends_installed": [],
        "approval_required_for": [
            "pentestagent",
            "decepticon",
            "strix",
            "kali_toolchains",
            "docker_sandboxes",
        ],
    }
    if as_json:
        click.echo(json.dumps(payload, indent=2))
        return
    click.echo("Mode:                     defensive read-only")
    click.echo("Active execution:         disabled (approval gate)")
    click.echo("Supported formats:        sarif_2.1.0, bandit_json, generic_json")
    click.echo(f"Max report size:          {MAX_REPORT_BYTES} bytes")
    click.echo(f"Offline concepts:         {len(payload['knowledge_concepts'])}")
    click.echo("External backends:        none installed (requires explicit approval)")


@cyber.command("explain", help="Explain a defensive cybersecurity concept offline.")
@click.argument("concept", type=str)
@click.option("--json", "as_json", is_flag=True, help="Output JSON explanation.")
def explain_cmd(concept: str, as_json: bool) -> None:
    from openjarvis.security.cyber_intelligence import explain_security_concept

    try:
        entry = explain_security_concept(concept)
    except Exception as exc:
        _handle_error(exc)
        return
    if as_json:
        click.echo(json.dumps(entry.to_dict(), indent=2))
        return
    click.echo(f"{entry.title}: {entry.summary}")
    click.echo(f"Legitimate uses: {entry.legitimate_uses}")
    click.echo("Defensive checks:")
    for chk in entry.defensive_checks:
        click.echo(f"  - {chk}")
    click.echo(f"Note: {entry.caveat}")


@cyber.command("analyze", help="Analyze a local JSON security report (read-only).")
@click.argument("report_path", type=click.Path(exists=True, dir_okay=False))
@click.option("--json", "as_json", is_flag=True, help="Output JSON normalized report.")
def analyze_cmd(report_path: str, as_json: bool) -> None:
    import os
    import stat

    from openjarvis.security.cyber_intelligence import (
        MAX_REPORT_BYTES,
        CyberReportAnalyzer,
        CyberReportError,
    )

    p = Path(report_path)
    fd = -1
    try:
        flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
        try:
            fd = os.open(str(p), flags)
        except OSError as exc:
            raise CyberReportError(
                "Refusing to open report file (missing, unreadable, or symlink)."
            ) from exc
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise CyberReportError("Report path must be a regular file.")
        if st.st_size > MAX_REPORT_BYTES:
            raise CyberReportError(
                f"Report file exceeds maximum allowed size ({MAX_REPORT_BYTES} bytes)."
            )
        with os.fdopen(fd, "rb") as fh:
            fd = -1
            raw = fh.read(MAX_REPORT_BYTES + 1)
        if len(raw) > MAX_REPORT_BYTES:
            raise CyberReportError(
                f"Report file exceeds maximum allowed size ({MAX_REPORT_BYTES} bytes)."
            )
        report = CyberReportAnalyzer().analyze_bytes(raw)
    except Exception as exc:
        if fd >= 0:
            os.close(fd)
        _handle_error(exc)
        return

    if as_json:
        click.echo(json.dumps(report.to_dict(), indent=2))
        return
    click.echo(f"Format:      {report.source_format}")
    click.echo(
        f"Findings:    {report.total_findings} total "
        f"({report.unique_findings} unique, {report.duplicate_count} duplicates)"
    )
    click.echo(f"Severities:  {json.dumps(report.severity_counts)}")
    click.echo(f"Notice:      {report.untrusted_notice}")


@cyber.command("plan", help="Generate a non-executing defensive assessment plan.")
@click.option("--target", "targets", multiple=True, required=True, help="Named target.")
@click.option("--ownership", required=True, help="Ownership/authorization evidence.")
@click.option("--passive-only/--allow-active-plan", default=True)
@click.option("--time-window", type=int, default=60, show_default=True)
@click.option("--json", "as_json", is_flag=True, help="Output JSON plan.")
def plan_cmd(
    targets: tuple[str, ...],
    ownership: str,
    passive_only: bool,
    time_window: int,
    as_json: bool,
) -> None:
    from openjarvis.security.cyber_intelligence import (
        AssessmentScope,
        plan_defensive_assessment,
    )

    try:
        scope = AssessmentScope(
            named_targets=targets,
            ownership_evidence=ownership,
            passive_only=passive_only,
            time_window_minutes=time_window,
            explicit_user_approval=False,
        )
        plan = plan_defensive_assessment(scope)
    except Exception as exc:
        _handle_error(exc)
        return

    if as_json:
        click.echo(json.dumps(plan.to_dict(), indent=2))
        return
    click.echo(f"Targets:          {', '.join(scope.named_targets)}")
    click.echo(f"Passive only:     {'yes' if scope.passive_only else 'no'}")
    click.echo("Execution:        disabled (planning only)")
    click.echo("Passive steps:")
    for step in plan.passive_steps:
        click.echo(f"  - {step}")
    for w in plan.warnings:
        click.echo(f"Warning: {w}")


__all__ = ["cyber"]
