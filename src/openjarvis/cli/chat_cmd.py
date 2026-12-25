"""``jarvis chat`` — interactive multi-turn chat REPL."""

from __future__ import annotations

import time


import logging
import sys
from typing import List, Optional

import click
from rich.console import Console
from rich.markdown import Markdown
from rich.markup import escape

from openjarvis.cli._runtime_panel import runtime_cli_options
from openjarvis.cli._tool_names import resolve_tool_names
from openjarvis.cli._voice_chat import VOICE_EXIT, VoiceSession, read_voice_input, speak
from openjarvis.core.config import load_config
from openjarvis.core.events import EventBus
from openjarvis.core.types import Message, Role
from openjarvis.memory import publish_completed_exchange

logger = logging.getLogger(__name__)


def _safe_rich_label(value: object) -> str:
    """Strip terminal controls and escape Rich markup in dynamic labels."""
    from openjarvis.cli._model_switch import sanitize_model_id

    return escape(sanitize_model_id(str(value)))


def _read_input(prompt: str = "You> ") -> Optional[str]:
    """Read user input with graceful EOF handling."""
    try:
        return input(prompt)
    except (EOFError, KeyboardInterrupt):
        return None


@click.command()
@click.option("-e", "--engine", "engine_key", default=None, help="Engine backend.")
@click.option(
    "-m",
    "--model",
    "model_name",
    default=None,
    help=(
        "Model id. Omit or use ``smart`` for preset: [intelligence] model_chat / "
        "model_short / model_long / model_code, then default_model."
    ),
)
@click.option(
    "--pick-model",
    "pick_model",
    is_flag=True,
    default=False,
    help=(
        "Show the model list before chat. Bare ``jarvis`` already does this on a TTY "
        "unless JARVIS_SKIP_MODEL_PICK=1."
    ),
)
@click.option("-a", "--agent", "agent_name", default=None, help="Agent type.")
@click.option("--tools", default=None, help="Comma-separated tool names.")
@click.option("--system", "system_prompt", default=None, help="Custom system prompt.")
@click.option(
    "--persona",
    "persona_name",
    default=None,
    help=(
        "Named persona dir under ~/.openjarvis/personas/<name>/ "
        "(overrides config). Pass 'none' to disable all persona files."
    ),
)
@click.option(
    "--voice",
    "voice_mode",
    is_flag=True,
    default=False,
    help="Enable voice I/O: mic input with silence detection + TTS response playback.",
)
@click.option(
    "--wake",
    "wake_mode",
    is_flag=True,
    default=False,
    help="Enable continuous hands-free voice loop using wake-word ('Hey Tom' / 'Hey Jarvis').",
)
@click.option(
    "--overlay",
    "overlay_mode",
    is_flag=True,
    default=False,
    help="Enable floating transparent Wayland wake interface overlay.",
)
@click.option(
    "--no-audio-feedback",
    "no_audio_feedback",
    is_flag=True,
    default=False,
    help="Disable audio feedback (wake acknowledgment tone/beep) in hands-free mode.",
)
@click.option(
    "-d",
    "--daemon",
    "daemon_mode",
    is_flag=True,
    default=False,
    help="Run hands-free wake mode as a detached background daemon process.",
)
@click.option(
    "-q",
    "--quiet",
    "quiet_mode",
    is_flag=True,
    default=False,
    help="Suppress terminal progress/state output while preserving error logging.",
)
@click.option(
    "-i",
    "--image",
    "image_paths",
    multiple=True,
    default=(),
    help="Attach one or more local image files for multimodal analysis.",
)
@runtime_cli_options
def chat(
    engine_key: str | None,
    model_name: str | None,
    pick_model: bool,
    agent_name: str | None,
    tools: str | None,
    system_prompt: str | None,
    persona_name: str | None,
    voice_mode: bool,
    wake_mode: bool,
    num_ctx: int | None,
    num_gpu: int | None,
    skip_runtime_panel: bool,
    image_paths: tuple[str, ...] = (),
    overlay_mode: bool = False,
    no_audio_feedback: bool = False,
    daemon_mode: bool = False,
    quiet_mode: bool = False,
) -> None:
    """Start an interactive multi-turn chat session.

    Model: omit ``-m`` to use ``[intelligence] model_chat`` if set, else
    ``default_model``; ``-m smart`` is the same. Use ``--pick-model`` to open the
    engine list first (bare ``jarvis`` does this on a TTY unless
    ``JARVIS_SKIP_MODEL_PICK=1``).

    Commands during chat:
      /quit, /exit  — end session
      /clear        — clear conversation history
      /model        — show current model
      /runtime      — Ollama context + GPU offload for this session
      /help         — show available commands
      /history      — show conversation history

    Pass --voice to use microphone input (silence-detection) and hear responses
    read back via text-to-speech (kokoro local or OpenAI TTS).
    """
    console = Console(stderr=True)

    from openjarvis.security.root_check import check_and_exit_if_root

    check_and_exit_if_root("Tom")

    import os

    # 1. Overlay implies wake mode
    if overlay_mode:
        wake_mode = True

    # 2. Wake mode implies voice mode
    if wake_mode:
        voice_mode = True

    # 3. Argument conflict validation
    if daemon_mode:
        if not wake_mode:
            raise click.UsageError(
                "--daemon mode requires --wake or --overlay (interactive text chat requires terminal input)."
            )
        if pick_model:
            raise click.UsageError("--pick-model cannot be used with --daemon.")
        quiet_mode = True

    # 4. Handle detached daemon spawning if running as parent CLI process
    if daemon_mode and os.environ.get("_OPENJARVIS_DAEMON_CHILD") != "1":
        import subprocess
        from openjarvis.core.config import DEFAULT_CONFIG_DIR
        from openjarvis.desktop.service import get_running_tom_pid

        DEFAULT_CONFIG_DIR.mkdir(parents=True, exist_ok=True)
        log_file = DEFAULT_CONFIG_DIR / "tom_voice.log"
        pid_file = DEFAULT_CONFIG_DIR / "tom_voice.pid"

        # Check for active running instance to prevent duplicate daemons
        active_pid = get_running_tom_pid(pid_file=pid_file)
        if active_pid is not None:
            console.print(
                f"[bold yellow]Tom hands-free wake daemon is already running[/bold yellow] (PID {active_pid}). "
                "Duplicate instance prevented."
            )
            sys.exit(0)

        spawn_kwargs: dict = {}
        if sys.platform == "win32":
            spawn_kwargs["creationflags"] = (
                subprocess.CREATE_NO_WINDOW | subprocess.CREATE_NEW_PROCESS_GROUP
            )
        else:
            spawn_kwargs["start_new_session"] = True

        child_env = os.environ.copy()
        child_env["_OPENJARVIS_DAEMON_CHILD"] = "1"

        child_cmd = [sys.executable, "-m", "openjarvis.cli", "chat"]
        if engine_key:
            child_cmd.extend(["--engine", engine_key])
        if model_name:
            child_cmd.extend(["--model", model_name])
        if agent_name:
            child_cmd.extend(["--agent", agent_name])
        if tools:
            child_cmd.extend(["--tools", tools])
        if system_prompt:
            child_cmd.extend(["--system", system_prompt])
        if persona_name:
            child_cmd.extend(["--persona", persona_name])
        if wake_mode:
            child_cmd.append("--wake")
        if overlay_mode:
            child_cmd.append("--overlay")
        if no_audio_feedback:
            child_cmd.append("--no-audio-feedback")
        child_cmd.append("--quiet")
        if skip_runtime_panel:
            child_cmd.append("--skip-runtime-panel")
        if num_ctx is not None:
            child_cmd.extend(["--num-ctx", str(num_ctx)])
        if num_gpu is not None:
            child_cmd.extend(["--num-gpu", str(num_gpu)])
        for p in image_paths:
            child_cmd.extend(["-i", p])

        with open(log_file, "a") as log_fh:
            proc = subprocess.Popen(
                child_cmd,
                stdout=log_fh,
                stderr=log_fh,
                stdin=subprocess.DEVNULL,
                env=child_env,
                **spawn_kwargs,
            )

        try:
            pid_file.write_text(str(proc.pid))
        except Exception:
            pass

        console.print(f"[bold green]Tom hands-free wake daemon started[/bold green] (PID {proc.pid})")
        console.print(f"[dim]Log file: {log_file}[/dim]")
        sys.exit(0)

    # In child daemon process, clean up PID file on exit
    if os.environ.get("_OPENJARVIS_DAEMON_CHILD") == "1":
        import atexit

        def _cleanup_daemon_pid():
            try:
                from openjarvis.core.config import DEFAULT_CONFIG_DIR
                p_file = DEFAULT_CONFIG_DIR / "tom_voice.pid"
                if p_file.exists() and p_file.read_text().strip() == str(os.getpid()):
                    p_file.unlink(missing_ok=True)
            except Exception:
                pass

        atexit.register(_cleanup_daemon_pid)

    config = load_config()
    bus = EventBus(record_history=False)

    import dataclasses as _dc

    effective_mf = (
        _dc.replace(config.memory_files, persona_name=persona_name)
        if persona_name is not None
        else config.memory_files
    )

    # Resolve engine
    from openjarvis.engine import get_engine
    from openjarvis.intelligence import register_builtin_models

    register_builtin_models()

    resolved = get_engine(config, engine_key)
    if resolved is None:
        console.print("[red]No inference engine available.[/red]")
        sys.exit(1)

    engine_name, engine = resolved
    from openjarvis.cli._model_switch import (
        interactive_pick_model,
        resolve_chat_cli_model,
        tty_wants_model_picker,
    )

    model = ""
    if tty_wants_model_picker(pick_model):
        console.print(
            "[dim]Pick a model below, or press Enter for config default "
            "(intelligence presets / default_model).[/dim]\n",
        )
        picked = interactive_pick_model(console, engine)
        if picked:
            model = picked
    if not model:
        model = resolve_chat_cli_model(
            console=console,
            config=config,
            engine=engine,
            engine_name=engine_name,
            cli_model=model_name,
            chat_variant="chat",
        )
    if not model:
        console.print("[red]No model available.[/red]")
        sys.exit(1)

    from openjarvis.cli._runtime_panel import (
        ChatRuntimeOptions,
        interactive_pick_runtime_options,
        tty_wants_runtime_panel,
    )

    if engine_name != "ollama" and (num_ctx is not None or num_gpu is not None):
        raise click.UsageError(
            "--num-ctx and --num-gpu are supported only with --engine ollama"
        )
    if engine_name == "ollama" and tty_wants_runtime_panel(skip_runtime_panel):
        runtime_opts = interactive_pick_runtime_options(
            console,
            engine_name=engine_name,
            cli_num_ctx=num_ctx,
            cli_num_gpu=num_gpu,
        )
    elif engine_name == "ollama" and (num_ctx is not None or num_gpu is not None):
        runtime_opts = ChatRuntimeOptions(num_ctx=num_ctx, num_gpu=num_gpu)
    else:
        runtime_opts = ChatRuntimeOptions()
    engine_kwargs = runtime_opts.to_engine_kwargs(engine_name=engine_name)

    # Interactive chat is a first-class tool execution path. Apply the same
    # configured engine guardrails, RBAC, rate limiting, and audit bus as ask,
    # serve, and the SDK before constructing any agent.
    from openjarvis.security import setup_security

    security = setup_security(config, engine, bus)
    engine = security.engine

    # Resolve agent (optional)
    agent = None
    agent_key = agent_name
    if not agent_key and config.agent.default_agent and config.agent.default_agent not in ("simple", "none", "tom", "orchestrator"):
        agent_key = config.agent.default_agent
    if agent_key and agent_key != "none":
        try:
            import openjarvis.agents  # noqa: F401 — trigger registration
            from openjarvis.core.registry import AgentRegistry

            if AgentRegistry.contains(agent_key):
                agent_cls = AgentRegistry.get(agent_key)
                kwargs: dict = {"bus": bus}

                if getattr(agent_cls, "accepts_tools", False):
                    tool_names_list = resolve_tool_names(
                        tools,
                        getattr(config.tools, "enabled", None),
                        getattr(config.agent, "tools", None),
                    )
                    if tool_names_list:
                        import openjarvis.tools  # noqa: F401 — trigger registration
                        from openjarvis.core.registry import ToolRegistry
                        from openjarvis.tools._stubs import BaseTool

                        tool_instances = []
                        for tname in tool_names_list:
                            if ToolRegistry.contains(tname):
                                tcls = ToolRegistry.get(tname)
                                if isinstance(tcls, type) and issubclass(
                                    tcls, BaseTool
                                ):
                                    from openjarvis.tools._paths import file_tool_kwargs

                                    tool_instances.append(
                                        tcls(**file_tool_kwargs(tname, config))
                                    )
                                elif isinstance(tcls, BaseTool):
                                    tool_instances.append(tcls)
                        if tool_instances:
                            kwargs["tools"] = tool_instances
                    kwargs["max_turns"] = config.agent.max_turns

                    def _confirm(prompt: str) -> bool:
                        console.print(
                            f"[yellow]Confirm:[/yellow] {prompt} [y/N] ",
                            end="",
                        )
                        ans = input().strip().lower()
                        return ans in ("y", "yes")

                    kwargs["interactive"] = True
                    kwargs["confirm_callback"] = _confirm

                from openjarvis.security.runtime import agent_security_kwargs

                kwargs.update(
                    agent_security_kwargs(
                        agent_cls,
                        capability_policy=security.capability_policy,
                        rate_limiter=security.rate_limiter,
                        agent_id=agent_key,
                    )
                )

                import inspect as _inspect

                if (
                    "prompt_builder"
                    in _inspect.signature(agent_cls.__init__).parameters
                ):
                    from openjarvis.prompt.builder import SystemPromptBuilder

                    kwargs["prompt_builder"] = SystemPromptBuilder(
                        agent_template=config.agent.default_system_prompt or "",
                        memory_files_config=effective_mf,
                        system_prompt_config=config.system_prompt,
                    )

                agent = agent_cls(engine, model, **kwargs)
                from openjarvis.security.runtime import wire_agent_security

                wire_agent_security(
                    agent,
                    bus=bus,
                    capability_policy=security.capability_policy,
                    rate_limiter=security.rate_limiter,
                    agent_id=agent_key,
                )
                if agent is not None and engine_kwargs:
                    # Agents like NativeReActAgent do not accept engine_options
                    # in __init__; session opts live on BaseAgent._engine_options.
                    setattr(agent, "_engine_options", dict(engine_kwargs))
        except Exception as exc:
            console.print(
                f"[yellow]Agent '{_safe_rich_label(agent_key)}' failed: "
                f"{escape(str(exc))}[/yellow]"
            )

    # Keep voice state outside the core chat path so picker/runtime changes can
    # be layered independently. Loaded speech models live for this session.
    voice_session = VoiceSession(config) if voice_mode else None

    # Print banner
    voice_hint = (
        "  [magenta]Voice mode ON[/magenta] — type normally, or press Enter "
        "to speak; silence stops recording.\n"
        if voice_mode
        else ""
    )
    console.print(
        f"[green bold]OpenJarvis Chat[/green bold]\n"
        f"  Engine: [cyan]{_safe_rich_label(engine_name)}[/cyan]  "
        f"Model: [cyan]{_safe_rich_label(model)}[/cyan]"
        f"  Agent: [cyan]{_safe_rich_label(agent_key or 'tom')}[/cyan]\n"
        f"  Runtime: [cyan]{runtime_opts.summary(engine_name=engine_name)}[/cyan]\n"
        f"{voice_hint}"
        f"  Type /help for commands, /quit to exit.\n",
    )

    # Background-work status banner (disappears after first user message)
    from openjarvis.cli._bg_state import get_status
    from openjarvis.cli._chat_banner import render_startup_banner

    _banner = render_startup_banner(get_status())
    if _banner:
        console.print(f"[dim cyan]{_banner}[/dim cyan]")

    # Completion-notification dispatcher (fires once per task per session)
    from openjarvis.cli._chat_notifications import NotificationDispatcher

    _notifications = NotificationDispatcher(get_status())

    # Automatic long-term memory — extracts durable facts in the background.
    memory_service = None
    try:
        from openjarvis.memory import build_memory_service

        memory_service = build_memory_service(config, engine, model, event_bus=bus)
        if memory_service is not None:
            memory_service.start()
            console.print("[dim]  Memory: active[/dim]")
    except Exception as exc:
        console.print(f"[yellow]Memory service unavailable: {exc}[/yellow]")
        memory_service = None

    # The document backend and automatic fact store are separate persistence
    # mechanisms. Context injection combines both at read time so facts from
    # previous sessions are immediately available without a manual index step.
    memory_backend = None
    if config.agent.context_from_memory:
        from openjarvis.cli.ask import _get_memory_backend

        memory_backend = _get_memory_backend(config)

    # Conversation state
    if not system_prompt:
        from openjarvis.prompt.builder import SystemPromptBuilder

        builder = SystemPromptBuilder(
            agent_template=config.agent.default_system_prompt or "",
            memory_files_config=effective_mf,
            system_prompt_config=config.system_prompt,
        )
        system_prompt = builder.build()

    history: List[Message] = []
    if system_prompt:
        history.append(Message(role=Role.SYSTEM, content=system_prompt))

    if wake_mode:
        from openjarvis.speech.audio_stream import AudioStreamManager
        from openjarvis.speech.wakeword import WakeWordDetector
        from openjarvis.speech.interruption import InterruptionMonitor
        from openjarvis.speech.state_machine import TomVoiceStateMachine, VoiceState

        if not quiet_mode:
            console.print("[bold green]Tom Continuous Hands-Free Voice Mode Active[/bold green]")
            console.print(
                f"[dim cyan]Listening for wake-word ({config.speech.wakeword_model})… Press Ctrl+C to exit.[/dim cyan]\n"
            )

        with AudioStreamManager(input_sample_rate=16000, output_sample_rate=24000) as audio_mgr:
            wake_detector = WakeWordDetector(
                wakeword_model=config.speech.wakeword_model,
                threshold=config.speech.wakeword_threshold,
                cooldown_seconds=config.speech.wakeword_cooldown,
            )
            v_session = VoiceSession(config)
            stt_backend = v_session.get_stt_backend()
            tts_backend = v_session.get_tts_backend()

            interruption_mon = InterruptionMonitor(
                audio_manager=audio_mgr,
                stt_backend=stt_backend,
                energy_threshold=config.speech.interruption_energy_threshold,
                echo_multiplier=config.speech.interruption_echo_multiplier,
                cooldown_seconds=config.speech.interruption_cooldown,
            )

            def on_state(old_st: VoiceState, new_st: VoiceState) -> None:
                if quiet_mode:
                    return
                if new_st == VoiceState.WAKE_LISTEN:
                    console.print("[dim]Waiting for wake-word…[/dim]")
                elif new_st == VoiceState.USER_LISTEN:
                    console.print("[bold cyan]Listening for command… (speak now)[/bold cyan]")
                elif new_st == VoiceState.TRANSCRIBE:
                    console.print("[dim]Transcribing…[/dim]")
                elif new_st == VoiceState.THINK:
                    console.print("[dim]Thinking…[/dim]")
                elif new_st == VoiceState.SPEAK:
                    console.print("[dim]Speaking response… ('Tom, stop' to interrupt)[/dim]")

            def on_user_tx(text: str) -> None:
                if not quiet_mode:
                    console.print(f"[bold]You (voice):[/bold] {escape(text)}")
                logger.info("Voice Input: %s", text)

            def on_bot_resp(text: str) -> None:
                if not quiet_mode:
                    console.print(f"[bold green]Tom:[/bold green] {escape(text)}")
                logger.info("Tom Response: %s", text)

            effective_wake_ack = "none" if no_audio_feedback else config.speech.voice_wake_ack

            mem_monitor = None
            if getattr(config, "memory_monitor", None) and config.memory_monitor.enabled:
                from openjarvis.core.memory_monitor import MemoryPressureConfig, get_memory_monitor
                mm_cfg = MemoryPressureConfig(
                    warning_available_mb=config.memory_monitor.warning_available_mb,
                    critical_available_mb=config.memory_monitor.critical_available_mb,
                    warning_swap_percent=config.memory_monitor.warning_swap_percent,
                    critical_swap_percent=config.memory_monitor.critical_swap_percent,
                    hysteresis_mb=config.memory_monitor.hysteresis_mb,
                    poll_interval_seconds=config.memory_monitor.poll_interval_seconds,
                    enabled=config.memory_monitor.enabled,
                    meminfo_path=config.memory_monitor.meminfo_path,
                )
                mem_monitor = get_memory_monitor(config=mm_cfg)
                mem_monitor.start()

            state_machine = TomVoiceStateMachine(
                audio_manager=audio_mgr,
                wake_detector=wake_detector,
                interruption_monitor=interruption_mon,
                stt_backend=stt_backend,
                tts_backend=tts_backend,
                engine=engine if agent is None else None,
                agent=agent,
                model_name=model,
                system_prompt=system_prompt,
                voice_id=config.speech.voice_id,
                voice_speed=config.speech.voice_speed,
                silence_threshold=config.speech.interruption_energy_threshold,
                silence_seconds=config.speech.voice_silence_seconds,
                startup_silence_seconds=config.speech.voice_startup_silence_seconds,
                followup_silence_seconds=getattr(config.speech, "voice_followup_silence_seconds", 10.0),
                max_record_seconds=config.speech.voice_max_record_seconds,
                post_speech_cooldown=config.speech.voice_post_speech_cooldown,
                wake_ack=effective_wake_ack,
                streaming_tts=getattr(config.speech, "streaming_tts", True),
                inference_timeout=getattr(getattr(config.engine, "ollama", None), "timeout", 120.0),
                on_state_change=on_state,
                on_transcript=on_user_tx,
                on_response=on_bot_resp,
                confirm_callback=None,  # Dedicated spoken confirmation via CONFIRM_LISTEN state (no stdin deadlock)
                memory_monitor=mem_monitor,
            )

            if overlay_mode:
                try:
                    import threading
                    from PyQt6.QtCore import QTimer
                    from PyQt6.QtWidgets import QApplication
                    from openjarvis.ui.wake_overlay import FloatingWakeOverlay

                    qt_app = QApplication.instance() or QApplication(sys.argv[:1])
                    qt_app.setQuitOnLastWindowClosed(False)

                    # Periodic timer to allow Python signal handling (SIGINT/Ctrl+C)
                    sig_timer = QTimer()
                    sig_timer.start(250)
                    sig_timer.timeout.connect(lambda: None)

                    overlay = FloatingWakeOverlay()
                    overlay.bind_voice_state_machine(state_machine)

                    sm_thread = threading.Thread(target=state_machine.start, daemon=True)
                    sm_thread.start()

                    if not quiet_mode:
                        console.print("[dim cyan]Floating wake overlay active (Press Escape or say 'Goodbye Tom' to dismiss).[/dim cyan]")
                    try:
                        qt_app.exec()
                    except KeyboardInterrupt:
                        pass
                    finally:
                        state_machine.stop()
                except Exception as exc:
                    logger.warning("Could not launch Qt floating wake overlay (%s); falling back to console voice loop.", exc)
                    try:
                        state_machine.start()
                    except KeyboardInterrupt:
                        if not quiet_mode:
                            console.print("\n[dim]Voice loop stopped.[/dim]")
                    finally:
                        state_machine.stop()
            else:
                try:
                    state_machine.start()
                except KeyboardInterrupt:
                    if not quiet_mode:
                        console.print("\n[dim]Voice loop stopped.[/dim]")
                finally:
                    state_machine.stop()

            if mem_monitor is not None:
                mem_monitor.stop()

        if memory_service is not None:
            memory_service.stop()
        return

    active_images: Optional[List[str]] = list(image_paths) if image_paths else None

    # REPL loop
    while True:
        for note in _notifications.diff(get_status()):
            console.print(f"[dim cyan]{note}[/dim cyan]")

        if voice_mode:
            assert voice_session is not None
            result = read_voice_input(console, voice_session)
            if result is VOICE_EXIT:
                console.print("\n[dim]Goodbye![/dim]")
                break
            if result is None:
                continue  # nothing heard, loop again
            user_input = result
        else:
            user_input = _read_input()
            if user_input is None:
                console.print("\n[dim]Goodbye![/dim]")
                break
            user_input = user_input.strip()
            if not user_input:
                continue

        # Handle slash commands
        cmd = user_input.lower()
        if cmd in ("/quit", "/exit", "/q"):
            console.print("[dim]Goodbye![/dim]")
            break
        elif cmd == "/clear":
            history = []
            if system_prompt:
                history.append(Message(role=Role.SYSTEM, content=system_prompt))
            console.print("[dim]History cleared.[/dim]")
            continue
        elif cmd == "/model":
            console.print(
                f"Model: [cyan]{_safe_rich_label(model)}[/cyan]  "
                f"Engine: [cyan]{_safe_rich_label(engine_name)}[/cyan]"
            )
            continue
        elif cmd == "/runtime":
            console.print(
                f"Runtime: [cyan]{runtime_opts.summary(engine_name=engine_name)}[/cyan]"
            )
            if engine_kwargs:
                console.print(f"  engine kwargs: {engine_kwargs}")
            continue
        elif cmd.startswith("/image"):
            parts = user_input.split(maxsplit=1)
            if len(parts) < 2 or not parts[1].strip():
                console.print("[yellow]Usage: /image <path/to/image>[/yellow]")
            else:
                img_path = parts[1].strip()
                active_images = [img_path]
                console.print(f"[green]Attached image:[/green] {escape(img_path)}")
            continue
        elif cmd.startswith("/remember"):
            parts = user_input.split(maxsplit=1)
            if len(parts) < 2 or not parts[1].strip():
                console.print("[yellow]Usage: /remember <fact or preference>[/yellow]")
                continue
            rem_text = parts[1].strip()
            try:
                from openjarvis.memory import (
                    CATEGORY_ACTIVE_CONTEXT,
                    CATEGORY_PROJECT,
                    CATEGORY_USER_PROFILE,
                    SensitiveMemoryError,
                    get_tom_memory,
                )

                tom_mem = get_tom_memory()
                cat = CATEGORY_ACTIVE_CONTEXT
                low = rem_text.lower()
                if any(w in low for w in ("i prefer", "i like", "my name", "my favorite", "call me", "i work as")):
                    cat = CATEGORY_USER_PROFILE
                elif any(w in low for w in ("project", "architecture", "stack", "model", "pipeline", "decision")):
                    cat = CATEGORY_PROJECT

                tom_mem.add_memory(
                    category=cat,
                    key=f"fact_{int(time.time())}",
                    content=rem_text,
                    source="chat.slash_remember",
                )
                console.print(f"[green]Remembered ({cat}):[/green] {escape(rem_text)}")
            except SensitiveMemoryError as exc:
                console.print(f"[red]Cannot remember sensitive data: {exc}[/red]")
            except Exception as exc:
                console.print(f"[red]Failed to save memory: {exc}[/red]")
            continue
        elif cmd.startswith("/memory"):
            from openjarvis.memory import SensitiveMemoryError, get_tom_memory

            tom_mem = get_tom_memory()
            sub_parts = user_input.split()
            sub_cmd = sub_parts[1].lower() if len(sub_parts) > 1 else "list"
            if sub_cmd == "list":
                cat_filter = sub_parts[2].lower() if len(sub_parts) > 2 else None
                mems = tom_mem.list_memories(category=cat_filter, limit=20)
                if not mems:
                    console.print("[yellow]No persistent memories found.[/yellow]")
                else:
                    from rich.table import Table

                    t = Table(title=f"Tom Long-Term Memories ({len(mems)})")
                    t.add_column("ID", style="dim", width=12)
                    t.add_column("Category", style="cyan", width=14)
                    t.add_column("Key", style="bold", width=16)
                    t.add_column("Content")
                    t.add_column("Updated", style="dim", width=19)
                    for m in mems:
                        preview = m.content[:100] + ("..." if len(m.content) > 100 else "")
                        t.add_row(m.id, m.category, m.key, preview, m.to_dict()["updated_at_iso"])
                    console.print(t)
            elif sub_cmd == "search":
                if len(sub_parts) < 3:
                    console.print("[yellow]Usage: /memory search <query>[/yellow]")
                else:
                    sq = " ".join(sub_parts[2:])
                    results = tom_mem.retrieve(sq, top_k=5)
                    if not results:
                        console.print(f"[yellow]No memories matching '{escape(sq)}'.[/yellow]")
                    else:
                        from rich.table import Table

                        t = Table(title=f"Search Results for: {escape(sq)}")
                        t.add_column("#", width=3)
                        t.add_column("Score", width=8)
                        t.add_column("Category", style="cyan", width=14)
                        t.add_column("Key", style="bold", width=16)
                        t.add_column("Content")
                        for idx, r in enumerate(results, 1):
                            preview = r.content[:120] + ("..." if len(r.content) > 120 else "")
                            t.add_row(str(idx), f"{r.score:.3f}", r.category, r.key, preview)
                        console.print(t)
            elif sub_cmd == "update":
                if len(sub_parts) < 4:
                    console.print("[yellow]Usage: /memory update <id> <new_content>[/yellow]")
                else:
                    mid = sub_parts[2]
                    new_c = " ".join(sub_parts[3:])
                    try:
                        updated = tom_mem.update_memory(mid, new_c)
                        if updated:
                            console.print(f"[green]Updated memory {mid}.[/green]")
                        else:
                            console.print(f"[red]Memory {mid} not found.[/red]")
                    except SensitiveMemoryError as exc:
                        console.print(f"[red]Update blocked: {exc}[/red]")
            elif sub_cmd == "delete":
                if len(sub_parts) < 3:
                    console.print("[yellow]Usage: /memory delete <id>[/yellow]")
                else:
                    mid = sub_parts[2]
                    if tom_mem.delete_memory(mid):
                        console.print(f"[green]Deleted memory {mid}.[/green]")
                    else:
                        console.print(f"[red]Memory {mid} not found.[/red]")
            elif sub_cmd == "clear":
                console.print("[bold yellow]Are you sure you want to clear ALL persistent memories? [y/N]:[/bold yellow] ", end="")
                confirm_ans = input().strip().lower()
                if confirm_ans in ("y", "yes"):
                    cleared_cnt = tom_mem.clear_all_memories(confirm=True)
                    console.print(f"[green]Cleared {cleared_cnt} memories.[/green]")
                else:
                    console.print("[dim]Clear cancelled.[/dim]")
            else:
                console.print("[yellow]Available: /memory list, /memory search <q>, /memory update <id> <c>, /memory delete <id>, /memory clear[/yellow]")
            continue
        elif cmd == "/time":
            from openjarvis.situational import get_current_time

            t_now = get_current_time()
            console.print(f"[cyan]Current Time:[/cyan] {t_now.formatted} ({t_now.utc_offset})")
            continue
        elif cmd == "/system":
            from openjarvis.situational import get_system_health, get_top_processes

            h = get_system_health()
            console.print(
                f"[bold cyan]System Status:[/bold cyan]\n"
                f"  OS: [dim]{h.os_name} ({h.architecture})[/dim]\n"
                f"  CPU: [cyan]{h.cpu_percent}%[/cyan] ({h.cpu_count} cores)\n"
                f"  RAM: [cyan]{h.ram_used_gb} / {h.ram_total_gb} GB[/cyan] ({h.ram_percent}%)\n"
                f"  Disk: [cyan]{h.disk_free_gb} GB free[/cyan] ({h.disk_percent}% used)\n"
                f"  Battery: [cyan]{h.battery_status_str}[/cyan]\n"
                f"  Network: [{'green' if h.network_connected else 'red'}]{'Connected' if h.network_connected else 'Disconnected'}[/]\n"
            )
            top_p = get_top_processes(limit=3)
            if top_p:
                from rich.table import Table

                pt = Table(title="Top Processes", box=None)
                pt.add_column("PID", style="dim", width=6)
                pt.add_column("Name", style="bold", width=20)
                pt.add_column("CPU %", width=8)
                pt.add_column("Memory %", width=10)
                for proc in top_p:
                    pt.add_row(str(proc["pid"]), proc["name"], f"{proc['cpu_percent']}%", f"{proc['memory_percent']}%")
                console.print(pt)
            continue
        elif cmd.startswith("/task"):
            from openjarvis.situational import TomTaskManager

            tm = TomTaskManager()
            parts = user_input.split()
            sub = parts[1].lower() if len(parts) > 1 else "list"
            if sub in ("list", "pending"):
                tasks = tm.get_pending_tasks()
                if not tasks:
                    console.print("[yellow]No pending tasks.[/yellow]")
                else:
                    from rich.table import Table

                    tt = Table(title=f"Pending Tasks ({len(tasks)})")
                    tt.add_column("ID", style="dim", width=12)
                    tt.add_column("Priority", style="bold", width=10)
                    tt.add_column("Task")
                    tt.add_column("Deadline / Due", style="cyan", width=24)
                    for t in tasks:
                        prio_col = "red" if t.priority == "high" else ("yellow" if t.priority == "medium" else "dim")
                        due_col = "red bold" if t.is_overdue else "cyan"
                        tt.add_row(t.id, f"[{prio_col}]{t.priority.upper()}[/{prio_col}]", t.prompt, f"[{due_col}]{t.due_relative}[/{due_col}]")
                    console.print(tt)
            elif sub == "add":
                if len(parts) < 3:
                    console.print("[yellow]Usage: /task add <prompt> [priority: high|medium|low][/yellow]")
                else:
                    task_prompt = " ".join(parts[2:])
                    prio = "medium"
                    if "high" in task_prompt.lower():
                        prio = "high"
                    elif "low" in task_prompt.lower():
                        prio = "low"
                    tid = tm.create_task(task_prompt, priority=prio)
                    console.print(f"[green]Created task {tid} [{prio.upper()}]:[/green] {task_prompt}")
            elif sub in ("done", "complete"):
                if len(parts) < 3:
                    console.print("[yellow]Usage: /task done <task_id>[/yellow]")
                else:
                    tid = parts[2]
                    if tm.complete_task(tid):
                        console.print(f"[green]Marked task {tid} as completed.[/green]")
                    else:
                        console.print(f"[red]Task {tid} not found.[/red]")
            elif sub == "cancel":
                if len(parts) < 3:
                    console.print("[yellow]Usage: /task cancel <task_id>[/yellow]")
                else:
                    tid = parts[2]
                    if tm.cancel_task(tid):
                        console.print(f"[green]Cancelled task {tid}.[/green]")
                    else:
                        console.print(f"[red]Task {tid} not found.[/red]")
            elif sub in ("exec", "run"):
                if len(parts) < 3:
                    console.print("[yellow]Usage: /task exec <task_id>[/yellow]")
                else:
                    tid = parts[2]

                    def _task_confirm(prompt_msg: str) -> bool:
                        console.print(f"[yellow bold]Confirm:[/yellow bold] {prompt_msg} [y/N]: ", end="")
                        ans = input().strip().lower()
                        return ans in ("y", "yes")

                    res = tm.execute_task(tid, confirm_callback=_task_confirm)
                    if res.success:
                        console.print(f"[green]Task {tid} executed successfully in {res.duration_seconds}s:[/green]\n{res.result}")
                    else:
                        console.print(f"[red]Task {tid} failed:[/red] {res.error}")
            elif sub == "logs":
                if len(parts) < 3:
                    console.print("[yellow]Usage: /task logs <task_id>[/yellow]")
                else:
                    tid = parts[2]
                    logs = tm.get_task_logs(tid)
                    if not logs:
                        console.print(f"[yellow]No execution logs found for task {tid}.[/yellow]")
                    else:
                        from rich.table import Table

                        lt = Table(title=f"Run Logs for Task {tid}")
                        lt.add_column("ID", style="dim", width=6)
                        lt.add_column("Started", style="dim", width=20)
                        lt.add_column("Success", width=8)
                        lt.add_column("Result / Error")
                        for l in logs:
                            suc_str = "[green]YES[/green]" if l.get("success") else "[red]NO[/red]"
                            msg = l.get("result") or l.get("error") or ""
                            lt.add_row(str(l.get("id")), str(l.get("started_at")), suc_str, msg[:120])
                        console.print(lt)
            else:
                console.print("[yellow]Usage: /task [list|add <prompt>|done <id>|cancel <id>|exec <id>|logs <id>][/yellow]")
            continue
        elif cmd.startswith("/remind"):
            from openjarvis.automation.reminders import TomReminderService

            rem_svc = TomReminderService()
            parts = user_input.split(maxsplit=2)
            sub = parts[1].lower() if len(parts) > 1 else "list"
            if sub == "list":
                items = rem_svc.list_reminders(status="active")
                if not items:
                    console.print("[yellow]No active reminders scheduled.[/yellow]")
                else:
                    from rich.table import Table

                    rt = Table(title=f"Active Reminders ({len(items)})")
                    rt.add_column("ID", style="dim", width=12)
                    rt.add_column("Schedule", style="bold", width=10)
                    rt.add_column("Message")
                    rt.add_column("Scheduled For", style="cyan", width=26)
                    for r in items:
                        rt.add_row(r.id, r.schedule_type.upper(), r.message, r.remind_at_iso)
                    console.print(rt)
            elif sub == "cancel":
                if len(parts) < 3:
                    console.print("[yellow]Usage: /remind cancel <reminder_id>[/yellow]")
                else:
                    rid = parts[2].strip()
                    if rem_svc.cancel_reminder(rid):
                        console.print(f"[green]Cancelled reminder {rid}.[/green]")
                    else:
                        console.print(f"[red]Reminder {rid} not found.[/red]")
            else:
                # Delegate to natural language reminder parsing
                from openjarvis.automation.intent import get_automation_engine

                resp = get_automation_engine().process_query(user_input.replace("/remind", "remind me"))
                if resp:
                    console.print(f"[green]{resp}[/green]")
                else:
                    console.print("[yellow]Usage: /remind [list|cancel <id>|in 30 mins to <task>][/yellow]")
            continue
        elif cmd.startswith("/file"):
            from openjarvis.automation.file_ops import SafeFileOperations

            files = SafeFileOperations()
            parts = user_input.split(maxsplit=2)
            sub = parts[1].lower() if len(parts) > 1 else "help"
            if sub == "list":
                target = parts[2].strip() if len(parts) > 2 else "."
                res_list = files.list_directory(target)
                if res_list.success:
                    from rich.table import Table

                    ft = Table(title=f"Files in {res_list.path} ({len(res_list.entries)})")
                    ft.add_column("Type", width=6)
                    ft.add_column("Name")
                    ft.add_column("Size (bytes)", style="dim", width=14)
                    for e in res_list.entries:
                        k = "[DIR]" if e["is_dir"] else "[FILE]"
                        sz = str(e["size_bytes"]) if e["size_bytes"] is not None else "-"
                        ft.add_row(k, e["name"], sz)
                    console.print(ft)
                else:
                    console.print(f"[red]{res_list.error}[/red]")
            elif sub == "read":
                if len(parts) < 3:
                    console.print("[yellow]Usage: /file read <path>[/yellow]")
                else:
                    target = parts[2].strip()
                    res_read = files.read_file(target)
                    if res_read.success:
                        console.print(f"[dim]File: {res_read.path}[/dim]\n```\n{res_read.content}\n```")
                    else:
                        console.print(f"[red]{res_read.error}[/red]")
            elif sub == "mkdir":
                if len(parts) < 3:
                    console.print("[yellow]Usage: /file mkdir <path>[/yellow]")
                else:
                    target = parts[2].strip()
                    res_mk = files.create_directory(target)
                    if res_mk.success:
                        console.print(f"[green]{res_mk.message}[/green]")
                    else:
                        console.print(f"[red]{res_mk.error}[/red]")
            elif sub == "delete":
                if len(parts) < 3:
                    console.print("[yellow]Usage: /file delete <path>[/yellow]")
                else:
                    target = parts[2].strip()
                    cli_cb = files.permission_mgr.create_cli_confirmation_callback()
                    res_del = files.delete_file(target, confirm_callback=cli_cb)
                    if res_del.success:
                        console.print(f"[green]{res_del.message}[/green]")
                    else:
                        console.print(f"[red]{res_del.error}[/red]")
            else:
                console.print("[yellow]Usage: /file [list <dir>|read <path>|mkdir <dir>|delete <path>][/yellow]")
            continue
        elif cmd.startswith("/exec"):
            from openjarvis.automation.terminal import CommandExecutor

            cmd_parts = user_input.split(maxsplit=1)
            if len(cmd_parts) < 2 or not cmd_parts[1].strip():
                console.print("[yellow]Usage: /exec <command>[/yellow]")
            else:
                c_line = cmd_parts[1].strip()

                def _exec_confirm(prompt_msg: str) -> bool:
                    console.print(f"[yellow bold]Confirm:[/yellow bold] {prompt_msg} [y/N]: ", end="")
                    ans = input().strip().lower()
                    return ans in ("y", "yes")

                exec_res = CommandExecutor().execute(c_line, confirm_callback=_exec_confirm)
                if exec_res.success:
                    out = exec_res.stdout.strip() or "(no stdout output)"
                    console.print(f"[green]Command completed:[/green]\n```\n{out}\n```")
                else:
                    console.print(f"[red]Command failed (code {exec_res.returncode}):[/red]\n{exec_res.error}")
            continue
        elif cmd == "/status":
            from openjarvis.situational import get_situational_engine

            ctx = get_situational_engine().build_situational_context()
            console.print(Markdown(ctx))
            continue
        elif cmd == "/agents":
            from openjarvis.orchestration import get_tom_orchestrator

            statuses = get_tom_orchestrator().get_agents_status()
            console.print("[bold]Tom Specialist Agents:[/bold]")
            for st in statuses:
                console.print(
                    f"  • [bold cyan]{st['name']}[/bold cyan] ({st['role']}) - Status: [green]{st['status']}[/green]"
                )
                console.print(f"    Allowed Tools: {', '.join(st['tools'])} | Model: {st['model']}")
            continue
        elif cmd == "/help":
            console.print(
                "[bold]Commands:[/bold]\n"
                "  /quit, /exit  — end session\n"
                "  /clear        — clear conversation\n"
                "  /model        — show model info\n"
                "  /runtime      — Ollama context + GPU offload for this session\n"
                "  /image        — attach a local image (e.g. /image screenshot.png)\n"
                "  /remember     — remember a fact (e.g. /remember I like concise answers)\n"
                "  /memory       — list, search, update, delete, or clear memories\n"
                "  /time         — display current system time and timezone\n"
                "  /system       — check host health, RAM, CPU, disk, battery\n"
                "  /task         — view and manage tasks: list, add, done, cancel, exec, logs\n"
                "  /remind       — schedule or list reminders (e.g. /remind in 30 mins to call Ravi)\n"
                "  /file         — safe file operations: list, read, mkdir, delete\n"
                "  /exec         — controlled command execution (e.g. /exec git status)\n"
                "  /status       — show complete situational and project briefing\n"
                "  /agents       — list active specialist subagents and capabilities\n"
                "  /history      — show conversation\n"
                "  /help         — this message"
            )
            continue
        elif cmd == "/history":
            if not history:
                console.print("[dim]No history yet.[/dim]")
            else:
                for msg in history:
                    role_str = msg.role if isinstance(msg.role, str) else msg.role.value
                    role = role_str.upper()
                    console.print(f"[bold]{role}:[/bold] {msg.content[:200]}")
            continue

        # Check explicit conversational remembering (e.g. 'Tom, remember that...')
        import re
        rem_match = re.match(
            r"^(?:tom[,\s]+)?(?:please\s+)?remember\s+(?:that\s+)?(.+)$",
            user_input,
            re.IGNORECASE,
        )
        if rem_match:
            from openjarvis.memory import (
                CATEGORY_ACTIVE_CONTEXT,
                CATEGORY_PROJECT,
                CATEGORY_USER_PROFILE,
                SensitiveMemoryError,
                get_tom_memory,
            )

            rem_text = rem_match.group(1).strip()
            cat = CATEGORY_ACTIVE_CONTEXT
            low = rem_text.lower()
            # Detect user preference statements for USER_PROFILE category
            if any(w in low for w in ("i prefer", "i like", "my name", "my favorite", "call me", "i work as", "my preferred")):
                cat = CATEGORY_USER_PROFILE
            elif any(w in low for w in ("project", "architecture", "stack", "model", "pipeline", "decision")):
                cat = CATEGORY_PROJECT
            try:
                get_tom_memory().add_memory(
                    category=cat,
                    key=f"fact_{int(time.time())}",
                    content=rem_text,
                    source="chat.natural_remember",
                )
                console.print(f"[dim green]✓ Saved to memory ({cat})[/dim green]")
            except SensitiveMemoryError as exc:
                console.print(f"[red]Cannot save sensitive data to memory: {exc}[/red]")

        # Check direct situational reasoning and automation queries (time, tasks, reminders, files, commands)
        try:
            from openjarvis.situational import get_situational_engine

            def _chat_confirm(prompt_msg: str) -> bool:
                console.print(f"[yellow bold]Confirm:[/yellow bold] {prompt_msg} [y/N]: ", end="")
                ans = input().strip().lower()
                return ans in ("y", "yes")

            sit_direct = get_situational_engine().answer_situational_query(
                user_input,
                confirm_callback=_chat_confirm,
            )
            if sit_direct:
                history.append(Message(role=Role.USER, content=user_input))
                history.append(Message(role=Role.ASSISTANT, content=sit_direct))
                console.print()
                console.print(Markdown(sit_direct))
                console.print()
                if voice_mode:
                    assert voice_session is not None
                    speak(sit_direct, console, voice_session)
                publish_completed_exchange(bus, user_input, sit_direct, source="cli.chat")
                continue
        except Exception as _exc:
            logger.debug("Situational direct answer failed: %s", _exc)

        # Add user message
        history.append(Message(role=Role.USER, content=user_input))

        generation_history = history
        agent_context_message = None
        if config.agent.context_from_memory:
            try:
                from openjarvis.memory import load_configured_facts
                from openjarvis.tools.storage.context import (
                    ContextConfig,
                    inject_context,
                )

                if memory_service is not None and hasattr(memory_service, "list_facts"):
                    facts = memory_service.list_facts()
                else:
                    facts = load_configured_facts(config)
                ctx_cfg = ContextConfig(
                    top_k=config.memory.context_top_k,
                    min_score=config.memory.context_min_score,
                    max_context_tokens=config.memory.context_max_tokens,
                )
                context_messages = inject_context(
                    user_input,
                    [] if agent is not None else history,
                    memory_backend,
                    config=ctx_cfg,
                    facts=facts,
                )
                if agent is not None:
                    if context_messages:
                        agent_context_message = context_messages[0]
                else:
                    generation_history = context_messages
            except Exception:
                logger.debug("Failed to inject memory context", exc_info=True)

        # Tom persistent long-term memory retrieval for context continuity
        tom_mem_prompt = ""
        try:
            from openjarvis.memory import get_tom_memory

            _tom_m = get_tom_memory()
            rel_mems = _tom_m.retrieve(user_input, top_k=3)
            if rel_mems:
                tom_mem_prompt = _tom_m.format_for_prompt(rel_mems, max_tokens=350)
        except Exception as _exc:
            logger.debug("Failed to retrieve Tom long-term memories: %s", _exc)

        # Situational context injection (temporal, system, tasks, projects)
        sit_context = ""
        try:
            from openjarvis.situational import get_situational_engine

            sit_context = get_situational_engine().build_situational_context()
        except Exception as _exc:
            logger.debug("Failed to build situational context: %s", _exc)

        combined_context = f"{sit_context}\n\n{tom_mem_prompt}".strip()
        if combined_context:
            generation_history = list(generation_history)
            if generation_history and generation_history[0].role == Role.SYSTEM:
                generation_history[0] = Message(
                    role=Role.SYSTEM,
                    content=f"{generation_history[0].content}\n\n{combined_context}",
                )
            else:
                generation_history.insert(0, Message(role=Role.SYSTEM, content=combined_context))

        # Generate response even when optional memory context is unavailable.
        try:
            if agent is not None:
                from openjarvis.agents._stubs import AgentContext

                agent_context = AgentContext()
                if agent_context_message is not None:
                    agent_context.conversation.add(agent_context_message)
                # Pass memory-enhanced history, including system context.
                # The agent's _build_messages() folds system messages into
                # its leading system prompt. Exclude the current user turn:
                # agent.run() appends that input itself.
                for msg in generation_history[:-1]:
                    if msg.role != Role.SYSTEM:
                        agent_context.conversation.add(msg)
                response = agent.run(user_input, context=agent_context)
                content = (
                    response.content if hasattr(response, "content") else str(response)
                )
            else:
                from openjarvis.orchestration import get_tom_orchestrator

                def _chat_ack(msg: str) -> None:
                    console.print(f"[dim cyan]Tom: {msg}[/dim cyan]")

                orchestrator = get_tom_orchestrator()
                orchestrator.engine = engine
                orchestrator.model = model
                orchestrator._engine_name = engine_name
                orchestrator._engine_options = dict(engine_kwargs)

                cli_confirm = None
                try:
                    cli_confirm = orchestrator.permission_manager.create_cli_confirmation_callback()
                except Exception as _exc:
                    logger.debug("Failed to create CLI confirmation callback: %s", _exc)
                    cli_confirm = _chat_confirm

                current_images = active_images
                active_images = None  # Consume one-shot attachment for subsequent dialogue turns

                content = orchestrator.process_query(
                    user_input,
                    is_voice=voice_mode,
                    confirm_callback=cli_confirm,
                    on_ack=_chat_ack,
                    history=generation_history[:-1],
                    images=current_images,
                )

            history.append(Message(role=Role.ASSISTANT, content=content))
            console.print()
            console.print(Markdown(content))
            console.print()
            if voice_mode:
                assert voice_session is not None
                speak(content, console, voice_session)

            publish_completed_exchange(
                bus,
                user_input,
                content,
                source="cli.chat",
            )

            # Record interaction to episodic memory for context continuity
            if len(user_input) > 5 and len(content) > 5 and not user_input.lower().startswith(("/remember", "remember")):
                try:
                    from openjarvis.memory import get_tom_memory

                    get_tom_memory().save_episode(
                        title=f"Chat: {user_input[:40]}",
                        content=f"User: {user_input}\nTom: {content[:300]}",
                    )
                except Exception:
                    pass
        except KeyboardInterrupt:
            console.print("\n[dim]Generation interrupted.[/dim]")
        except Exception as exc:
            err_msg = str(exc)
            if "ConnectError" in err_msg or "Connection refused" in err_msg:
                console.print(
                    "\n[red]Connection Error: Could not connect to Ollama.[/red]\n"
                    "[yellow]Hint: Ensure Ollama is running (`ollama serve`).[/yellow]\n"
                )
            elif "not found" in err_msg.lower() and "model" in err_msg.lower():
                console.print(
                    f"\n[red]Model Error: {err_msg}[/red]\n"
                    f"[yellow]Hint: Ensure the model is pulled (`ollama pull {model}`).[/yellow]\n"
                )
            else:
                console.print(f"\n[red]Error: {exc}[/red]\n")

    if memory_service is not None:
        memory_service.stop()


__all__ = ["chat"]
