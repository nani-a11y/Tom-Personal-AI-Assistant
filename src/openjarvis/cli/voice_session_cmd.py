"""Lazy-loaded CLI commands for Tom's PersonaPlex-inspired local voice session."""

from __future__ import annotations

import json
import sys

import click


def _handle_error(exc: Exception) -> None:
    click.echo(f"Error: {exc}", err=True)
    sys.exit(1)


@click.group(
    help=(
        "PersonaPlex-inspired local interruptible voice session "
        "(near-duplex, CPU-friendly)."
    )
)
def voice_session() -> None:
    """Inspect local voice session capabilities, languages, and configuration."""


@voice_session.command("status", help="Show local voice session capability status.")
@click.option("--json", "as_json", is_flag=True, help="Output JSON status.")
def status_cmd(as_json: bool) -> None:
    from openjarvis.speech.duplex_session import (
        DEFAULT_MAX_AUDIO_BYTES,
        DEFAULT_MAX_QUEUE_CHUNKS,
        DEFAULT_SILENCE_ENDPOINT_MS,
        DEFAULT_VOICE_ID,
        KOKORO_SUPPORTED_LANGS,
    )

    payload = {
        "mode": "interruptible_half_duplex",
        "true_full_duplex": False,
        "streaming_sentences": True,
        "barge_in_supported": True,
        "default_voice": DEFAULT_VOICE_ID,
        "silence_endpoint_ms": DEFAULT_SILENCE_ENDPOINT_MS,
        "max_audio_bytes": DEFAULT_MAX_AUDIO_BYTES,
        "max_queue_chunks": DEFAULT_MAX_QUEUE_CHUNKS,
        "persist_audio": False,
        "cloud_fallback": False,
        "kokoro_tts_languages": sorted(KOKORO_SUPPORTED_LANGS.keys()),
    }
    if as_json:
        click.echo(json.dumps(payload, indent=2))
        return
    click.echo("Mode:               interruptible half-duplex (near-duplex)")
    click.echo("True full-duplex:   no (neural S2S requires 16 GB+ VRAM GPU)")
    click.echo("Sentence streaming: enabled")
    click.echo("Barge-in cancel:    enabled")
    click.echo(f"Default voice:      {DEFAULT_VOICE_ID}")
    click.echo(f"Silence endpoint:   {DEFAULT_SILENCE_ENDPOINT_MS} ms")
    click.echo(f"Audio buffer cap:   {DEFAULT_MAX_AUDIO_BYTES} bytes")
    click.echo("Audio persistence:  disabled")
    click.echo("Cloud fallback:     disabled")
    click.echo(
        "Kokoro TTS langs:   " + ", ".join(sorted(KOKORO_SUPPORTED_LANGS.keys()))
    )


@voice_session.command("languages", help="Show local STT/TTS language matrix.")
@click.option("--json", "as_json", is_flag=True, help="Output JSON language matrix.")
def languages_cmd(as_json: bool) -> None:
    from openjarvis.speech.duplex_session import (
        KOKORO_SUPPORTED_LANGS,
        LOCAL_STT_KNOWN_LANGS,
    )

    rows = [
        {
            "language": lang,
            "stt_known": True,
            "kokoro_tts_supported": lang in KOKORO_SUPPORTED_LANGS,
            "kokoro_code": KOKORO_SUPPORTED_LANGS.get(lang),
        }
        for lang in sorted(LOCAL_STT_KNOWN_LANGS)
    ]
    if as_json:
        click.echo(json.dumps(rows, indent=2))
        return
    for row in rows:
        tts_lbl = "yes" if row["kokoro_tts_supported"] else "no (text fallback)"
        click.echo(f"- {row['language']}: STT=known, Kokoro TTS={tts_lbl}")


@voice_session.command("check-config", help="Validate local voice session config.")
@click.option("--voice", default="bm_george", show_default=True)
@click.option("--speed", type=float, default=1.0, show_default=True)
@click.option("--language", default="auto", show_default=True)
@click.option("--endpoint-ms", type=int, default=650, show_default=True)
def check_config_cmd(voice: str, speed: float, language: str, endpoint_ms: int) -> None:
    from openjarvis.speech.duplex_session import (
        LanguageFlowPolicy,
        LocalVoiceSessionConfig,
    )

    try:
        cfg = LocalVoiceSessionConfig(
            voice_id=voice,
            voice_speed=speed,
            language=language,
            silence_endpoint_ms=endpoint_ms,
        )
        lang_res = LanguageFlowPolicy.resolve(configured_language=language)
    except Exception as exc:
        _handle_error(exc)
        return
    msg = (
        f"Configuration valid (voice={cfg.voice_id}, speed={cfg.voice_speed}, "
        f"lang={lang_res.response_language}, "
        f"tts_supported={lang_res.tts_language_supported}, cloud_fallback=False)."
    )
    click.echo(msg)


__all__ = ["voice_session"]
