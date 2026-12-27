"""Lazy-loaded CLI commands for the optional local NVIDIA PersonaPlex backend."""

from __future__ import annotations

import json
import sys

import click


def _handle_error(exc: Exception) -> None:
    click.echo(f"Error: {exc}", err=True)
    sys.exit(1)


@click.group(
    help=(
        "Optional local NVIDIA PersonaPlex full-duplex voice backend "
        "(disabled by default)."
    )
)
def personaplex() -> None:
    """Inspect hardware feasibility, configuration, and readiness for PersonaPlex."""


@personaplex.command(
    "hardware", help="Assess local hardware feasibility for PersonaPlex-7B."
)
@click.option("--json", "as_json", is_flag=True, help="Output JSON assessment.")
def hardware_cmd(as_json: bool) -> None:
    from openjarvis.speech.personaplex import assess_hardware_feasibility

    hw = assess_hardware_feasibility()
    if as_json:
        click.echo(json.dumps(hw.to_dict(), indent=2))
        return
    click.echo(f"Platform:          {hw.platform} (Python {hw.python_version})")
    click.echo(f"CPU cores:         {hw.cpu_cores}")
    click.echo(
        f"RAM:               {hw.ram_total_mb} MB total / "
        f"{hw.ram_available_mb} MB available"
    )
    if hw.nvidia_gpu_present:
        click.echo(
            f"NVIDIA GPU:        {hw.gpu_name} "
            f"({hw.gpu_vram_mb} MB, driver {hw.gpu_driver})"
        )
    else:
        click.echo("NVIDIA GPU:        none detected")
    click.echo(f"Audio devices:     {'yes' if hw.audio_devices_available else 'no'}")
    click.echo(f"Feasibility:       {hw.feasibility}")
    click.echo(f"Reason:            {hw.reason}")
    click.echo(f"Fallback stack:    {hw.fallback_recommendation}")


@personaplex.command(
    "status", help="Show multi-stage PersonaPlex readiness (read-only)."
)
@click.option(
    "--endpoint",
    default="http://127.0.0.1:8998",
    show_default=True,
    help="Local loopback PersonaPlex server endpoint.",
)
@click.option("--model-path", default="", help="Optional local model directory path.")
@click.option(
    "--enabled", is_flag=True, default=False, help="Evaluate status as enabled."
)
@click.option("--json", "as_json", is_flag=True, help="Output JSON status.")
def status_cmd(endpoint: str, model_path: str, enabled: bool, as_json: bool) -> None:
    from openjarvis.speech.personaplex import PersonaPlexConfig, PersonaPlexProvider

    try:
        cfg = PersonaPlexConfig(
            enabled=enabled,
            endpoint=endpoint,
            model_path=model_path,
        )
        svc = PersonaPlexProvider(config=cfg)
        st = svc.check_status()
    except Exception as exc:
        _handle_error(exc)
        return

    if as_json:
        click.echo(json.dumps(st.to_dict(), indent=2))
        return
    click.echo(f"Enabled:           {'yes' if st.enabled else 'no'}")
    click.echo(f"Endpoint:          {st.endpoint}")
    pkg_label = "yes" if st.package_available else "no (isolated venv required)"
    click.echo(f"Package installed: {pkg_label}")
    click.echo(f"Model installed:   {'yes' if st.model_installed else 'no'}")
    click.echo(f"Endpoint reached:  {'yes' if st.endpoint_reachable else 'no'}")
    click.echo(f"Model loaded:      {'yes' if st.model_loaded else 'no'}")
    click.echo(f"Audio devices:     {'yes' if st.audio_devices_available else 'no'}")
    click.echo(f"Hardware:          {st.hardware_feasible}")
    click.echo(f"Inference ready:   {'yes' if st.inference_ready else 'no'}")
    click.echo("Cloud fallback:    disabled")
    click.echo(f"License notice:    {st.license_notice}")
    click.echo(f"Fallback stack:    {st.fallback_recommendation}")
    if st.error:
        click.echo(f"Note:              {st.error}")


@personaplex.command(
    "check-config", help="Validate PersonaPlex endpoint and persona config."
)
@click.option(
    "--endpoint",
    default="http://127.0.0.1:8998",
    show_default=True,
    help="Local loopback PersonaPlex server endpoint.",
)
@click.option("--voice", default="", help="Optional voice prompt identifier.")
@click.option("--persona", default="", help="Optional persona prompt text.")
def check_config_cmd(endpoint: str, voice: str, persona: str) -> None:
    from openjarvis.speech.personaplex import PersonaPlexConfig

    try:
        cfg = PersonaPlexConfig(
            enabled=False,
            endpoint=endpoint,
            voice_prompt=voice,
            persona_prompt=persona,
        )
    except Exception as exc:
        _handle_error(exc)
        return
    click.echo(f"Configuration valid (endpoint={cfg.endpoint}, cloud_fallback=False).")


@personaplex.command(
    "session",
    help=(
        "Attempt to start an explicit local PersonaPlex voice session "
        "(fails closed if unavailable)."
    ),
)
@click.option(
    "--endpoint",
    default="http://127.0.0.1:8998",
    show_default=True,
    help="Local loopback PersonaPlex server endpoint.",
)
@click.option(
    "--enable", is_flag=True, default=False, help="Explicitly opt into PersonaPlex."
)
def session_cmd(endpoint: str, enable: bool) -> None:
    from openjarvis.speech.personaplex import (
        FALLBACK_VOICE_STACK,
        PersonaPlexConfig,
        PersonaPlexProvider,
    )

    if not (hasattr(sys.stdin, "isatty") and sys.stdin.isatty()):
        _handle_error(
            PermissionError(
                "Interactive TTY confirmation is required to start a voice session."
            )
        )
        return
    try:
        cfg = PersonaPlexConfig(enabled=enable, endpoint=endpoint)
        svc = PersonaPlexProvider(config=cfg)
        buf = svc.acquire_session_slot(user_initiated=True)
        svc.release_session_slot(buf)
    except Exception as exc:
        _handle_error(exc)
        return

    click.echo(
        "PersonaPlex session preflight passed. "
        "Note: Phase 1 provides the optional local foundation and readiness gate; "
        f"live audio streaming uses {FALLBACK_VOICE_STACK} until a compatible "
        "NVIDIA GPU and isolated moshi.server are active."
    )


__all__ = ["personaplex"]
