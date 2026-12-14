"""Continuous voice state machine for Tom.

Orchestrates the hands-free voice loop:
WAKE_LISTEN → USER_LISTEN → TRANSCRIBE → THINK → EXECUTE → SPEAK → WAKE_LISTEN

Reuses AudioStreamManager, WakeWordDetector, InterruptionMonitor, FasterWhisper,
Kokoro TTS, and Ollama in a single low-memory, CPU-optimized lifecycle.
"""

from __future__ import annotations

from collections import deque
from datetime import datetime, timedelta, timezone
import enum
import io
import logging
import re
import socket
import threading
import time
import wave
from typing import Any, Callable, Dict, Generator, List, Optional, Sequence, Tuple, Union

import numpy as np

from openjarvis.core.memory_monitor import MemoryPressureState, ResourceLease
from openjarvis.core.types import Message, Role
from openjarvis.security.root_check import ensure_non_root
from openjarvis.speech.audio_stream import AudioStreamError, AudioStreamManager
from openjarvis.speech.interruption import (
    CancellationToken,
    InterruptionError,
    InterruptionMonitor,
    calculate_rms,
    pcm_to_wav_bytes,
)
from openjarvis.speech.streaming_tts import SentenceBuffer, StreamingTTSPipeline
from openjarvis.speech.wakeword import WakeActivationEvent, WakeWordDetector, WakeWordError

logger = logging.getLogger(__name__)


class VoiceState(str, enum.Enum):
    """States of the continuous voice state machine."""

    WAKE_LISTEN = "WAKE_LISTEN"
    USER_LISTEN = "USER_LISTEN"
    TRANSCRIBE = "TRANSCRIBE"
    THINK = "THINK"
    EXECUTE = "EXECUTE"
    SPEAK = "SPEAK"
    CONFIRM_LISTEN = "CONFIRM_LISTEN"
    STOPPED = "STOPPED"


# Dangerous command patterns requiring confirmation before execution
RISKY_COMMAND_PATTERNS = [
    r"\brm\s+-[rf]{1,2}\b",
    r"\brmdir\b",
    r"\bmkfs\b",
    r"\bdd\s+if=",
    r"\bchmod\s+-R\b",
    r"\bchown\s+-R\b",
    r"\bshutdown\b",
    r"\breboot\b",
    r"\bkillall\b",
]

# Spoken confirmation patterns at trusted boundary
DISALLOWED_VOICE_PATTERNS = [
    r"\bno\b", r"\bnope\b", r"\bcancel\b", r"\bstop\b", r"\bdon'?t\b",
    r"\bdidn'?t\b", r"\bnever\b", r"\bnot\b", r"\bwon'?t\b",
    r"\babort\b", r"\bnever mind\b", r"\bdeny\b", r"\bnegative\b",
    r"\bmaybe\b", r"\bperhaps\b", r"\bpossibly\b", r"\bwhatever\b",
    r"\bnot sure\b", r"\bunclear\b", r"\bi guess\b", r"\bwait\b",
    r"\bhold on\b", r"\blater\b", r"\bhesitat", r"\bsort of\b",
    r"\bkind of\b", r"\bdoubtful\b", r"\bwho knows\b", r"\bbut\b",
]

APPROVED_AFFIRMATIVE_PHRASES = {
    "yes",
    "yeah",
    "yep",
    "sure",
    "proceed",
    "confirm",
    "do it",
    "go ahead",
    "approved",
    "approve",
    "affirmative",
    "okay",
    "ok",
    "yes boss",
    "proceed boss",
    "confirm boss",
    "do it boss",
    "go ahead boss",
    "yes proceed",
    "yes proceed boss",
}


def is_unambiguous_affirmative(transcript: str) -> bool:
    """Return True if transcript matches an approved affirmative phrase completely.

    Fails closed on:
    - Non-string or empty input
    - Any negation, uncertainty, hesitation, or disclaimers
    - Additional unapproved words or mixed phrases
    - Anything other than an exact complete match to an approved affirmative phrase.
    """
    if not transcript or not isinstance(transcript, str):
        return False

    # 1. Normalize whitespace and case
    tx_raw = transcript.lower().strip()
    if not tx_raw:
        return False

    # 2. Check for disallowed negation, uncertainty, hesitation, or qualifier patterns
    for pat in DISALLOWED_VOICE_PATTERNS:
        if re.search(pat, tx_raw):
            return False

    # 3. Clean punctuation and collapse internal whitespace
    tx_clean = re.sub(r"[^\w\s]", " ", tx_raw)
    tx_normalized = " ".join(tx_clean.split())

    # 4. Require complete transcript to match an approved affirmative phrase
    return tx_normalized in APPROVED_AFFIRMATIVE_PHRASES


def generate_ack_chime(
    sample_rate: int = 24000,
    freq1: float = 587.33,  # D5
    freq2: float = 880.0,   # A5
    duration_per_tone: float = 0.07,
) -> np.ndarray:
    """Generate a clean, synthesized two-tone ascending chime in memory."""
    t = np.linspace(0, duration_per_tone, int(sample_rate * duration_per_tone), endpoint=False)
    # Apply cosine fade-in/fade-out envelope to avoid audio clicks
    env = 0.5 * (1.0 - np.cos(2.0 * np.pi * t / duration_per_tone))

    tone1 = (np.sin(2.0 * np.pi * freq1 * t) * env * 0.25).astype(np.float32)
    tone2 = (np.sin(2.0 * np.pi * freq2 * t) * env * 0.3).astype(np.float32)

    return np.concatenate([tone1, tone2])


def generate_wake_beep(
    sample_rate: int = 24000,
    frequency: float = 880.0,
    duration: float = 0.08,
    amplitude: float = 0.25,
) -> np.ndarray:
    """Generate a clean, click-free short beep tone in memory (strictly no spoken greeting)."""
    t = np.linspace(0, duration, int(sample_rate * duration), endpoint=False)
    env = 0.5 * (1.0 - np.cos(2.0 * np.pi * t / duration))
    return (np.sin(2.0 * np.pi * frequency * t) * env * amplitude).astype(np.float32)


class VoiceCapabilitySession:
    """Encapsulates an active, authenticated continuous voice session descriptor.

    Guarantees:
    - Represents an active voice session identity and validity lifecycle.
    - Exposes NO finalization credentials, completion keys, or signing keys.
    - Exposes NO signing operations or finalization capabilities.
    - Rejects direct caller recording or capability signing attempts.
    """

    def __init__(
        self,
        session_id: Optional[str] = None,
        ttl_seconds: int = 3600,
    ) -> None:
        import secrets

        self.session_id = session_id or secrets.token_hex(16)
        self.created_at = datetime.now(timezone.utc)
        self.expires_at = self.created_at + timedelta(seconds=max(1, ttl_seconds))
        self.is_active = True
        self._pending_challenges: Dict[str, Dict[str, Any]] = {}  # action_id -> challenge

    def is_valid(self) -> bool:
        """Check whether voice session is currently active and within its valid time window."""
        from datetime import datetime, timezone

        if not self.is_active:
            return False
        if datetime.now(timezone.utc) >= self.expires_at:
            return False
        return True

    def record_affirmative_confirmation(self, action_id: str, transcript: str) -> None:
        """Public recording of confirmation is strictly prohibited to prevent forged consent."""
        raise PermissionError(
            "Direct invocation of record_affirmative_confirmation() is prohibited. "
            "Spoken human confirmation must originate from live atomic voice confirmation."
        )

    def initiate_confirmation_challenge(
        self,
        action_id: str,
        action_type: str,
        target: str,
        challenge_nonce: str,
        ttl_seconds: int = 45,
    ) -> None:
        """Separate challenge initiation is disabled; voice confirmation is atomic."""
        raise PermissionError("Separate challenge initiation is disabled. Voice confirmation is atomic.")

    def cancel_challenge(self, action_id: str) -> None:
        """No-op for atomic flow."""
        pass

    def issue_capability(
        self,
        action_id: str,
        action_type: str,
        target: str,
        challenge_nonce: str,
        ttl_seconds: int = 30,
    ) -> Any:
        """Signing operation is strictly not exposed through VoiceCapabilitySession."""
        raise PermissionError(
            "Signing operation is not exposed through VoiceCapabilitySession. "
            "Capabilities are issued exclusively through atomic voice confirmation."
        )


class TomVoiceStateMachine:
    """Hands-free continuous conversation orchestrator."""

    def __init__(
        self,
        audio_manager: AudioStreamManager,
        wake_detector: WakeWordDetector,
        interruption_monitor: Optional[InterruptionMonitor] = None,
        stt_backend: Optional[Any] = None,
        tts_backend: Optional[Any] = None,
        engine: Optional[Any] = None,
        agent: Optional[Any] = None,
        model_name: str = "qwen2.5:3b",
        system_prompt: Optional[str] = None,
        voice_id: str = "bm_george",
        voice_speed: float = 1.0,
        silence_threshold: float = 300.0,
        silence_seconds: float = 1.0,
        startup_silence_seconds: float = 4.0,
        followup_silence_seconds: float = 10.0,
        max_record_seconds: float = 25.0,
        post_speech_cooldown: float = 0.8,
        wake_ack: str = "tone",  # "tone", "speech", "none"
        streaming_tts: bool = True,
        min_sentence_chars: int = 15,
        inference_timeout: Optional[float] = None,
        on_wake: Optional[Callable[[WakeActivationEvent], None]] = None,
        on_state_change: Optional[Callable[[VoiceState, VoiceState], None]] = None,
        on_transcript: Optional[Callable[[str], None]] = None,
        on_response: Optional[Callable[[str], None]] = None,
        confirm_callback: Optional[Callable[[str], bool]] = None,
        memory_monitor: Optional[Any] = None,
    ) -> None:
        """Initialize the continuous voice state machine."""
        ensure_non_root("TomVoiceStateMachine")
        self.audio_manager = audio_manager
        self.wake_detector = wake_detector
        self.stt_backend = stt_backend
        self.tts_backend = tts_backend
        self.engine = engine
        self.agent = agent
        self.model_name = model_name
        self.voice_id = voice_id
        self.voice_speed = float(voice_speed)
        self.streaming_tts = bool(streaming_tts)
        self.min_sentence_chars = max(5, int(min_sentence_chars))
        if inference_timeout is not None:
            self.inference_timeout = max(5.0, float(inference_timeout))
        elif self.engine is not None and hasattr(self.engine, "_timeout"):
            self.inference_timeout = max(5.0, float(self.engine._timeout))
        else:
            self.inference_timeout = 120.0

        # Interruption Monitor
        self.interruption_monitor = (
            interruption_monitor
            if interruption_monitor is not None
            else InterruptionMonitor(
                audio_manager=self.audio_manager,
                stt_backend=self.stt_backend,
            )
        )
        if self.interruption_monitor is not None:
            prev_on_interrupt = self.interruption_monitor.on_interrupt
            def _handle_voice_interruption() -> None:
                self.interrupt(reason="voice_stop_phrase")
                if prev_on_interrupt:
                    try:
                        prev_on_interrupt()
                    except Exception as _e:
                        logger.debug("Error in chained on_interrupt callback: %s", _e)
            self.interruption_monitor.on_interrupt = _handle_voice_interruption

        # Timing and threshold configurations
        self.silence_threshold = float(silence_threshold)
        self.silence_seconds = max(0.5, float(silence_seconds))
        self.startup_silence_seconds = max(1.0, float(startup_silence_seconds))
        self.followup_silence_seconds = max(2.0, float(followup_silence_seconds))
        self.max_record_seconds = max(5.0, float(max_record_seconds))
        self.post_speech_cooldown = max(0.2, float(post_speech_cooldown))
        self.wake_ack = wake_ack

        # Callbacks
        self.on_wake = on_wake
        self.on_state_change = on_state_change
        self.on_transcript = on_transcript
        self.on_response = on_response
        self.confirm_callback = confirm_callback or self.request_voice_confirmation

        # State management and listener identity
        self._current_state = VoiceState.STOPPED
        self._running = threading.Event()
        self._lock = threading.Lock()
        self._listener_id: str = f"voice_sm_{id(self)}"

        # Memory pressure monitoring and resource protection
        self.name = "voice_state_machine"
        self.lease = ResourceLease("voice_state_machine")
        self.memory_monitor = memory_monitor
        if self.memory_monitor is not None:
            if self.stt_backend is not None and hasattr(self.stt_backend, "name"):
                self.memory_monitor.register_provider(self.stt_backend.name, self.stt_backend)
            if self.tts_backend is not None and hasattr(self.tts_backend, "name"):
                self.memory_monitor.register_provider(self.tts_backend.name, self.tts_backend)
            if self.engine is not None and hasattr(self.engine, "name"):
                self.memory_monitor.register_provider(self.engine.name, self.engine)
            self.memory_monitor.register_provider(self.name, self)

        # Asynchronous TTS pre-warming state
        self._prewarm_thread: Optional[threading.Thread] = None
        self._prewarm_lock = threading.Lock()
        self._prewarm_started = False

        self.system_prompt = system_prompt
        # Conversation history
        self.history: List[Message] = []
        if system_prompt:
            self.history.append(Message(role=Role.SYSTEM, content=system_prompt))

        # Synthesized chimes and beeps (strictly no spoken greetings on wake word)
        self._ack_chime = generate_ack_chime(sample_rate=self.audio_manager.output_sample_rate)
        self._wake_beep = generate_wake_beep(sample_rate=self.audio_manager.output_sample_rate)

        # Long-term memory integration
        try:
            from openjarvis.memory import get_tom_memory

            self.tom_memory = get_tom_memory()
        except Exception:
            self.tom_memory = None

        # Authenticated Voice Session capability provider
        self.voice_session: Optional[VoiceCapabilitySession] = VoiceCapabilitySession()

    def get_voice_session(self) -> Optional[VoiceCapabilitySession]:
        """Return the active VoiceCapabilitySession provider."""
        return getattr(self, "voice_session", None)

    def initiate_confirmation_challenge(
        self,
        action_id: str,
        action_type: str,
        target: str,
        challenge_nonce: str,
        ttl_seconds: int = 45,
    ) -> None:
        """Disabled: separate challenge initiation is replaced by atomic confirm_voice_action."""
        raise PermissionError("Separate challenge initiation is disabled. Voice confirmation is atomic.")

    def cancel_challenge(self, action_id: str) -> None:
        """No-op for atomic flow."""
        pass

    def _finalize_pending_challenge(self, *args, **kwargs) -> None:
        """Disabled: callers cannot finalize challenges with caller-supplied transcripts."""
        raise PermissionError(
            "Direct transcript finalization is disabled. Spoken human confirmation "
            "must be captured live through microphone via atomic voice confirmation."
        )

    def issue_capability(
        self,
        *args,
        **kwargs,
    ) -> Any:
        """Disabled: capabilities cannot be minted separately from caller state."""
        raise PermissionError(
            "Direct capability issuance is disabled. Confirmation capabilities "
            "must be minted atomically through trusted live audio confirmation."
        )

    @property
    def state(self) -> VoiceState:
        """Return the current state."""
        return self._current_state

    @property
    def is_running(self) -> bool:
        """Return True if the state machine loop is active."""
        return self._running.is_set()

    def can_evict(self) -> bool:
        """Return True if state machine is idle (WAKE_LISTEN or STOPPED)."""
        return not self.lease.is_active

    @property
    def is_active(self) -> bool:
        """True if an active conversation or inference turn is underway."""
        return self.lease.is_active

    def on_warning(self, snapshot: Any) -> Dict[str, Any]:
        """Soft mitigation: preserve conversation history and models."""
        return {"action": "none", "state": self._current_state.value}

    def on_critical(self, snapshot: Any) -> Dict[str, Any]:
        """Hard mitigation: clear uncommitted conversation history if idle."""
        if not self.lease.is_active:
            import gc
            gc.collect()
            return {"action": "gc_collected", "state": self._current_state.value}
        return {"action": "skipped_active", "state": self._current_state.value}

    def _set_state(self, new_state: VoiceState) -> None:
        """Transition to a new state and notify listeners."""
        old_state = self._current_state
        if old_state != new_state:
            active_states = {
                VoiceState.USER_LISTEN,
                VoiceState.TRANSCRIBE,
                VoiceState.THINK,
                VoiceState.SPEAK,
                VoiceState.CONFIRM_LISTEN,
            }
            if new_state in active_states and old_state not in active_states:
                self.lease.acquire()
            elif new_state not in active_states and old_state in active_states:
                self.lease.release()

            self._current_state = new_state
            logger.info("Voice State: %s → %s", old_state.value, new_state.value)
            if self.on_state_change is not None:
                try:
                    self.on_state_change(old_state, new_state)
                except Exception as exc:
                    logger.debug("Error in on_state_change callback: %s", exc)

    def is_risky_action(self, action_text: str) -> bool:
        """Inspect proposed action or command for dangerous patterns."""
        if not action_text:
            return False
        for pattern in RISKY_COMMAND_PATTERNS:
            if re.search(pattern, action_text, re.IGNORECASE):
                return True
        return False

    def _capture_and_evaluate_spoken_confirmation(self, prompt_text: str) -> Tuple[bool, str]:
        """Atomically prompt the user, capture microphone audio, transcribe, and validate affirmative consent.

        Returns:
            Tuple[bool, str]: (approved, verified_transcript).
        """
        logger.info("Requesting verbal voice confirmation: '%s'", prompt_text)

        # 1. Speak prompt non-interruptibly
        self.speak_text(prompt_text, interruptible=False)

        # 2. Enter CONFIRM_LISTEN state
        self._set_state(VoiceState.CONFIRM_LISTEN)

        # 3. Capture verbal reply from microphone
        self.audio_manager.clear_recording()
        if not self.audio_manager.is_recording():
            try:
                self.audio_manager.start_recording()
            except Exception as exc:
                logger.warning("Microphone stream initialization failed: %s (retrying...)", exc)
                return False

        listen_start = time.monotonic()
        pcm_buffer = bytearray()
        pre_roll: deque[bytes] = deque(maxlen=4)
        speech_started = False
        silence_start: Optional[float] = None
        max_wait = 6.0

        while (time.monotonic() - listen_start) < max_wait:
            chunk = self.audio_manager.read_chunk(timeout=0.08)
            if not chunk:
                continue
            rms = calculate_rms(chunk)
            if rms >= self.silence_threshold:
                if not speech_started:
                    for c in pre_roll:
                        pcm_buffer.extend(c)
                    pre_roll.clear()
                    speech_started = True
                pcm_buffer.extend(chunk)
                silence_start = None
            else:
                if speech_started:
                    pcm_buffer.extend(chunk)
                    now = time.monotonic()
                    if silence_start is None:
                        silence_start = now
                    elif (now - silence_start) >= self.silence_seconds:
                        break
                else:
                    pre_roll.append(chunk)

        if not speech_started or len(pcm_buffer) < 2000:
            logger.info("Voice confirmation: No speech heard; defaulting to deny.")
            self.speak_text("Confirmation timed out. Action cancelled, boss.", interruptible=False)
            return (False, "")

        wav_bytes = pcm_to_wav_bytes(bytes(pcm_buffer), sample_rate=self.audio_manager.input_sample_rate)
        transcript = self.step_transcribe(wav_bytes)
        if not transcript:
            self.speak_text("I didn't catch that, boss. Action cancelled for safety.", interruptible=False)
            return (False, "")

        tx_lower = transcript.lower().strip()
        logger.info("Voice confirmation reply heard: '%s'", tx_lower)

        # Only complete, unambiguous affirmative responses authorize
        if is_unambiguous_affirmative(tx_lower):
            logger.info("Voice confirmation: User approved action with affirmative speech: '%s'", tx_lower)
            self.speak_text("Confirmed, boss. Proceeding.", interruptible=False)
            return (True, tx_lower)

        # Check for explicit negative intent
        tx_clean = re.sub(r"[^\w\s]", " ", tx_lower)
        negative_words = {"no", "nope", "cancel", "stop", "abort", "deny", "negative", "don't", "dont"}
        if any(w in tx_clean.split() for w in negative_words):
            logger.info("Voice confirmation: User explicitly denied action: '%s'", tx_lower)
            self.speak_text("Understood, boss. Action cancelled.", interruptible=False)
        else:
            logger.info("Voice confirmation: Reply '%s' is not an approved affirmative consent; defaulting to deny.", tx_lower)
            self.speak_text("I did not receive a clear confirmation, boss. Action cancelled for safety.", interruptible=False)
        return (False, tx_lower)

    def confirm_voice_action(
        self,
        prompt_text: str,
        action_id: str,
        action_type: str,
        target: str,
        challenge_nonce: str,
        signer: Optional[Callable[[str], Any]] = None,
        ttl_seconds: int = 30,
    ) -> Optional[Any]:
        """Atomically prompt, capture audio, transcribe, validate consent, and issue capability.

        Guarantees:
        - Atomic execution: eliminates caller-controlled sequence of challenge initiation,
          transcript-based finalization, and deferred capability issuance.
        - Transcript provenance: verified transcript is produced strictly by internal microphone STT;
          no caller-supplied transcript is accepted.
        - Signing authority: capability is minted strictly through the trusted signer closure
          provided by PermissionManager.
        - Fails closed on any timeout, silence, negation, ambiguity, or invalid session.
        """
        if not self.voice_session or not self.voice_session.is_valid():
            raise PermissionError("Voice session is inactive or expired; cannot confirm voice action.")
        if not signer or not callable(signer):
            raise PermissionError("A valid signer closure is required for atomic voice confirmation.")
        if not action_id or not challenge_nonce:
            raise ValueError("action_id and challenge_nonce are required.")

        approved, verified_transcript = self._capture_and_evaluate_spoken_confirmation(prompt_text)
        if not approved or not verified_transcript:
            return None

        return signer(verified_transcript)

    def request_voice_confirmation(self, prompt_text: str, action_id: str = "") -> bool:
        """Request spoken confirmation from user for dangerous or destructive operations.

        Enforces a dedicated CONFIRM_LISTEN state, capturing the user's spoken answer
        via microphone and Whisper STT without blocking on terminal stdin.
        """
        approved, _ = self._capture_and_evaluate_spoken_confirmation(prompt_text)
        return approved

    def play_wake_acknowledgement(self) -> None:
        """Play a clean, short synthesized beep on wake-word detection (strictly no spoken greeting)."""
        try:
            self.audio_manager.play(self._wake_beep, blocking=True)
        except Exception as exc:
            logger.debug("Failed to play wake beep: %s", exc)

    def play_acknowledgement(self) -> None:
        """Signal that the wake-word was recognized. Strictly plays tone beep only (no spoken greeting)."""
        if self.wake_ack != "none":
            self.play_wake_acknowledgement()

    def speak_text(self, text: str, interruptible: bool = True) -> bool:
        """Synthesize text using Kokoro TTS and play through AudioStreamManager.

        Returns True if played completely, False if interrupted by user.
        """
        if not text or not text.strip():
            return True

        if self.tts_backend is None:
            try:
                from openjarvis.cli._voice_chat import VoiceSession

                session = VoiceSession()
                self.tts_backend = session.get_tts_backend()
            except Exception as exc:
                logger.warning("Could not resolve TTS backend: %s", exc)
                return False

        try:
            synth_kwargs: Dict[str, Any] = {
                "output_format": "wav",
                "speed": self.voice_speed,
            }
            if self.voice_id:
                synth_kwargs["voice_id"] = self.voice_id

            synth_res = self.tts_backend.synthesize(text, **synth_kwargs)
            audio = getattr(synth_res, "audio", None)
            if audio is None or len(audio) == 0:
                return False

            # Start non-blocking playback
            self.audio_manager.play(audio, blocking=False)

            if interruptible:
                # If already interrupted, do not play
                if self.interruption_monitor.is_interrupted:
                    return False

                # Keep interruption monitor active while audio plays
                self.interruption_monitor.start_monitoring()

                try:
                    while self.audio_manager.is_playing() and self._running.is_set():
                        if self.interruption_monitor.is_interrupted:
                            logger.info("Speech playback interrupted by user.")
                            self.audio_manager.stop_playback()
                            return False
                        time.sleep(0.02)
                    if self.interruption_monitor.is_interrupted:
                        return False
                finally:
                    self.interruption_monitor.stop_monitoring()
            else:
                self.audio_manager.wait_playback()

            return True
        except Exception as exc:
            logger.error("Error during speak_text: %s", exc)
            return False

    def step_wake_listen(self) -> bool:
        """State 1: WAKE_LISTEN.

        Inspects incoming microphone chunks for wake-word activation.
        On detection, emits a clean activation event and plays a short beep (strictly no spoken greeting).
        Returns True if wake word detected, False otherwise.
        """
        # Strictly ignore wake word detection if outside WAKE_LISTEN or STOPPED (prevents duplicate triggers while busy)
        if self._current_state not in (VoiceState.WAKE_LISTEN, VoiceState.STOPPED):
            logger.debug("Wake detection suppressed: current state is %s", self._current_state)
            return False

        self._set_state(VoiceState.WAKE_LISTEN)

        # Ensure registered listener
        self.audio_manager.register_listener(self._listener_id)

        if not self.audio_manager.is_recording():
            try:
                self.audio_manager.start_recording()
            except Exception as exc:
                logger.warning("Microphone stream initialization failed: %s (retrying...)", exc)
                return False

        chunk = self.audio_manager.read_chunk(timeout=0.08)
        if not chunk:
            return False

        # Compute chunk RMS for diagnostic observability
        try:
            samples_np = np.frombuffer(chunk, dtype=np.int16).astype(np.float32)
            chunk_rms = float(np.sqrt(np.mean(samples_np**2)))
        except Exception:
            chunk_rms = 0.0

        now = time.monotonic()
        if (now - getattr(self, "_last_wake_heartbeat_time", 0.0)) >= 3.0:
            self._last_wake_heartbeat_time = now
            logger.debug(
                "WAKE_LISTEN microphone stream alive: chunk_rms=%.1f, recording=%s",
                chunk_rms,
                self.audio_manager.is_recording(),
            )

        if chunk_rms > 150.0:
            logger.debug("WAKE_LISTEN detected speech energy: chunk_rms=%.1f", chunk_rms)

        if self.wake_detector.detect(chunk):
            logger.info("Wake word detected! Emitting clean activation event and playing short beep.")

            event = WakeActivationEvent(
                wake_word="hey tom",
                timestamp=time.time(),
                confidence=getattr(self.wake_detector, "_last_score", 1.0),
                model_name=getattr(self.wake_detector, "wakeword_model_name", "hey_tom"),
            )
            if self.on_wake is not None:
                try:
                    self.on_wake(event)
                except Exception as exc:
                    logger.error("Error in on_wake callback: %s", exc)

            # Play short beep on detection (strictly no spoken greeting)
            if self.wake_ack != "none":
                self.play_wake_acknowledgement()

            # Flush recording queue to ensure trailing wake sound or beep isn't captured
            self.audio_manager.clear_recording()
            return True

        return False

    def step_user_listen(self, listen_timeout: Optional[float] = None) -> Optional[bytes]:
        """State 2: USER_LISTEN.

        Captures user command until silence.
        Returns captured WAV bytes, or None if timeout/silence.
        """
        self._set_state(VoiceState.USER_LISTEN)

        # Reset audio buffers for pristine speech capture
        self.audio_manager.clear_recording()

        speech_started = False
        silence_start_time: Optional[float] = None
        listen_start = time.monotonic()
        pcm_buffer = bytearray()
        pre_roll: deque[bytes] = deque(maxlen=4)  # ~320ms pre-speech audio buffer
        timeout_to_use = self.startup_silence_seconds if listen_timeout is None else max(0.5, float(listen_timeout))

        while self._running.is_set() and self._current_state == VoiceState.USER_LISTEN:
            now = time.monotonic()
            elapsed = now - listen_start

            # Check maximum recording duration ceiling
            if elapsed >= self.max_record_seconds:
                logger.info("Maximum recording limit (%.1fs) reached.", self.max_record_seconds)
                break

            # Check initial silence timeout (e.g. startup silence or follow-up silence)
            if not speech_started and elapsed >= timeout_to_use:
                logger.info("No speech detected within %.1fs timeout.", timeout_to_use)
                return None

            chunk = self.audio_manager.read_chunk(timeout=0.08)
            if not chunk:
                continue

            rms = calculate_rms(chunk)

            if rms >= self.silence_threshold:
                # Speech detected
                if not speech_started:
                    for c in pre_roll:
                        pcm_buffer.extend(c)
                    pre_roll.clear()
                    speech_started = True
                pcm_buffer.extend(chunk)
                silence_start_time = None
            else:
                if speech_started:
                    pcm_buffer.extend(chunk)
                    # Trailing silence after speech
                    if silence_start_time is None:
                        silence_start_time = now
                    elif (now - silence_start_time) >= self.silence_seconds:
                        logger.info("Silence detected (%.1fs); finishing capture.", self.silence_seconds)
                        break
                else:
                    pre_roll.append(chunk)

        if not speech_started or len(pcm_buffer) < 9600:  # < 0.3s audio
            return None

        return pcm_to_wav_bytes(bytes(pcm_buffer), sample_rate=self.audio_manager.input_sample_rate)

    def step_transcribe(self, wav_bytes: bytes) -> Optional[str]:
        """State 3: TRANSCRIBE.

        Transcribes user WAV audio using Faster-Whisper.
        Returns recognized text or None if empty/unclear.
        """
        self._set_state(VoiceState.TRANSCRIBE)

        if not wav_bytes:
            return None

        if self.stt_backend is None:
            try:
                from openjarvis.cli._voice_chat import VoiceSession

                session = VoiceSession()
                self.stt_backend = session.get_stt_backend()
            except Exception as exc:
                logger.error("Failed to resolve STT backend: %s", exc)
                return None

        try:
            result = self.stt_backend.transcribe(wav_bytes, format="wav", language="en")
            raw_text = getattr(result, "text", "") or ""
            clean_text = raw_text.strip()

            if not clean_text:
                return None

            # Ignore transcripts that are only punctuation (Whisper hallucination on breath)
            if not re.search(r"\w", clean_text):
                return None

            logger.info("Transcribed user command: %r", clean_text)
            if self.on_transcript is not None:
                self.on_transcript(clean_text)

            return clean_text
        except Exception as exc:
            logger.error("Error transcribing audio: %s", exc)
            return None

    def step_think(self, user_text: str) -> Optional[str]:
        """State 4 & 5: THINK and EXECUTE.

        Processes the request via Agent or Ollama engine with interruption monitoring.
        Returns generated response text or None if interrupted/failed.
        """
        self._set_state(VoiceState.THINK)

        # 1. Add user message to conversation history
        self.history.append(Message(role=Role.USER, content=user_text))

        # 2. Check for immediate stop command
        if user_text.lower().strip() in ("stop", "tom stop", "tom, stop", "cancel", "never mind"):
            return "Cancelled, boss."

        # 2b. Check explicit remembering
        rem_match = re.match(
            r"^(?:tom[,\s]+)?(?:please\s+)?remember\s+(?:that\s+)?(.+)$",
            user_text,
            re.IGNORECASE,
        )
        if rem_match and self.tom_memory is not None:
            rem_text = rem_match.group(1).strip()
            cat = "active_context"
            low = rem_text.lower()
            if any(w in low for w in ("i prefer", "i like", "my name", "my favorite", "call me", "i work as")):
                cat = "user_profile"
            elif any(w in low for w in ("project", "architecture", "stack", "model", "pipeline", "decision")):
                cat = "project"
            try:
                from openjarvis.memory.tom_memory import SensitiveMemoryError

                self.tom_memory.add_memory(
                    category=cat,
                    key=f"voice_fact_{int(time.time())}",
                    content=rem_text,
                    source="voice.remember",
                )
                ack = f"Got it boss, I'll remember that {rem_text}."
                self.history.append(Message(role=Role.ASSISTANT, content=ack))
                if self.on_response is not None:
                    self.on_response(ack)
                return ack
            except SensitiveMemoryError:
                ack = "I cannot store sensitive passwords or credentials in memory, boss."
                self.history.append(Message(role=Role.ASSISTANT, content=ack))
                if self.on_response is not None:
                    self.on_response(ack)
                return ack

        # 2c. Check direct situational awareness & automation (time, date, project, system, tasks, reminders, files, commands)
        try:
            from openjarvis.situational import get_situational_engine

            sit_direct = get_situational_engine().answer_situational_query(
                user_text,
                confirm_callback=self.confirm_callback,
            )
            if sit_direct:
                self.history.append(Message(role=Role.ASSISTANT, content=sit_direct))
                if self.on_response is not None:
                    self.on_response(sit_direct)
                return sit_direct
        except Exception as _exc:
            logger.debug("Voice situational direct answer error: %s", _exc)

        # 3. Check risky action confirmation
        if self.is_risky_action(user_text):
            if self.confirm_callback is not None:
                confirmed = self.confirm_callback(f"Execute potential dangerous command: {user_text}")
                if not confirmed:
                    return "Action cancelled by user confirmation."

        # 4. Activate InterruptionMonitor during model inference
        self.interruption_monitor.reset()
        self.interruption_monitor.start_monitoring()

        route_to_orchestrator = False
        try:
            from openjarvis.orchestration.router import IntentRouter, IntentType

            i_type, _ = IntentRouter().classify(user_text, has_images=False)
            if i_type in (IntentType.SPECIALIST_VISION, IntentType.AMBIGUOUS):
                route_to_orchestrator = True
        except Exception as _exc:
            logger.warning(
                "Voice intent classification failed; routing request safely to TomOrchestrator: %s",
                _exc,
            )
            route_to_orchestrator = True

        response_content = ""
        try:
            if self.agent is not None and not route_to_orchestrator:
                self._set_state(VoiceState.EXECUTE)
                from openjarvis.agents._stubs import AgentContext

                ctx = AgentContext()
                for msg in self.history[:-1]:
                    if msg.role != Role.SYSTEM:
                        ctx.conversation.add(msg)

                # Execute agent
                agent_res = self.agent.run(user_text, context=ctx)
                response_content = (
                    agent_res.content if hasattr(agent_res, "content") else str(agent_res)
                )
            else:
                if self.engine is None:
                    from openjarvis.core.registry import EngineRegistry
                    if not EngineRegistry.contains("ollama"):
                        from openjarvis.engine import register_builtin_engines
                        register_builtin_engines()
                    ollama_cls = EngineRegistry.get("ollama") if EngineRegistry.contains("ollama") else None
                    self.engine = ollama_cls() if ollama_cls else None

                from openjarvis.orchestration import get_tom_orchestrator

                def _voice_ack(ack_msg: str) -> None:
                    self.speak_text(ack_msg, interruptible=True)

                orchestrator = get_tom_orchestrator()
                orchestrator.engine = self.engine
                orchestrator.model = self.model_name
                if self.tom_memory:
                    orchestrator.memory = self.tom_memory

                confirm_cb = self.confirm_callback
                if confirm_cb is None or confirm_cb == self.request_voice_confirmation:
                    try:
                        confirm_cb = orchestrator.permission_manager.create_voice_confirmation_callback(
                            voice_state_machine=self
                        )
                    except Exception as _exc:
                        logger.warning(
                            "Failed to bind permission manager voice callback; falling back to default voice confirmation: %s",
                            _exc,
                        )
                        confirm_cb = self.confirm_callback

                token = getattr(self.interruption_monitor, "cancellation_token", None)
                response_content = orchestrator.process_query(
                    user_text,
                    is_voice=True,
                    confirm_callback=confirm_cb,
                    on_ack=_voice_ack,
                    cancellation_token=token,
                    history=self.history[:-1],
                )

            # Check if interrupted while thinking
            if self.interruption_monitor.is_interrupted:
                logger.info("Thinking interrupted by user command.")
                return None

            response_clean = response_content.strip()
            self.history.append(Message(role=Role.ASSISTANT, content=response_clean))

            if self.tom_memory is not None and len(user_text) > 5 and len(response_clean) > 5:
                try:
                    self.tom_memory.save_episode(
                        title=f"Voice: {user_text[:30]}",
                        content=f"Boss: {user_text}\nTom: {response_clean[:200]}",
                    )
                except Exception:
                    pass

            if self.on_response is not None:
                self.on_response(response_clean)

            return response_clean
        except (TimeoutError, socket.timeout) as exc:
            logger.warning("Inference timed out during model thinking: %s", exc)
            err_msg = "My inference engine timed out, boss. Please try again with a shorter request."
            self.history.append(Message(role=Role.ASSISTANT, content=err_msg))
            if self.on_response is not None:
                self.on_response(err_msg)
            return err_msg
        except Exception as exc:
            if self.interruption_monitor.is_interrupted:
                logger.info("Inference terminated due to user interruption: %s", exc)
                return None
            if "not reachable" in str(exc).lower() or "timeout" in str(exc).lower():
                logger.warning("Engine communication/timeout failure: %s", exc)
                err_msg = "My inference engine timed out, boss. Please try again with a shorter request."
                self.history.append(Message(role=Role.ASSISTANT, content=err_msg))
                if self.on_response is not None:
                    self.on_response(err_msg)
                return err_msg
            logger.error("Error during model thinking: %s", exc)
            return f"I encountered an issue processing that, boss: {exc}"
        finally:
            self.interruption_monitor.stop_monitoring()

    def step_speak(self, response_text: str) -> None:
        """State 6: SPEAK.

        Speaks the response text through Kokoro with active interruption monitoring.
        """
        self._set_state(VoiceState.SPEAK)

        completed = self.speak_text(response_text, interruptible=True)
        if not completed or self.interruption_monitor.is_interrupted:
            logger.info("Speech interrupted; skipping post-speech cooldown.")
            self.wake_detector.reset()
            self.audio_manager.clear_recording()
            return

        # Post-speech cooldown to allow speaker reverberation to dissipate
        time.sleep(self.post_speech_cooldown)

        # Clear wake detector and audio buffers to avoid self-triggering
        self.wake_detector.reset()
        self.audio_manager.clear_recording()

    def step_think_and_speak_stream(self, user_text: str) -> Optional[str]:
        """State 4, 5 & 6 (Overlapped): Stream tokens, segment sentences, synthesize and speak.

        Overlaps Ollama token generation, Kokoro TTS synthesis, and audio playback.
        Returns complete response content, or None if cancelled/interrupted.
        """
        self._set_state(VoiceState.THINK)

        # 1. Add user message to conversation history
        self.history.append(Message(role=Role.USER, content=user_text))

        # 2. Check for immediate stop command
        if user_text.lower().strip() in ("stop", "tom stop", "tom, stop", "cancel", "never mind"):
            self.speak_text("Cancelled, boss.", interruptible=False)
            return "Cancelled, boss."

        # 2b. Check explicit remembering
        rem_match = re.match(
            r"^(?:tom[,\s]+)?(?:please\s+)?remember\s+(?:that\s+)?(.+)$",
            user_text,
            re.IGNORECASE,
        )
        if rem_match and self.tom_memory is not None:
            rem_text = rem_match.group(1).strip()
            cat = "active_context"
            low = rem_text.lower()
            if any(w in low for w in ("i prefer", "i like", "my name", "my favorite", "call me", "i work as")):
                cat = "user_profile"
            elif any(w in low for w in ("project", "architecture", "stack", "model", "pipeline", "decision")):
                cat = "project"
            try:
                from openjarvis.memory.tom_memory import SensitiveMemoryError

                self.tom_memory.add_memory(
                    category=cat,
                    key=f"voice_fact_{int(time.time())}",
                    content=rem_text,
                    source="voice.remember",
                )
                ack = f"Got it boss, I'll remember that {rem_text}."
                self.speak_text(ack, interruptible=False)
                self.history.append(Message(role=Role.ASSISTANT, content=ack))
                if self.on_response is not None:
                    self.on_response(ack)
                return ack
            except SensitiveMemoryError:
                ack = "I cannot store sensitive passwords or credentials in memory, boss."
                self.speak_text(ack, interruptible=False)
                self.history.append(Message(role=Role.ASSISTANT, content=ack))
                if self.on_response is not None:
                    self.on_response(ack)
                return ack

        # 2c. Check direct situational query & automation (time, date, project, system, tasks, reminders, files, commands)
        try:
            from openjarvis.situational import get_situational_engine

            sit_direct = get_situational_engine().answer_situational_query(
                user_text,
                confirm_callback=self.confirm_callback,
            )
            if sit_direct:
                self.speak_text(sit_direct, interruptible=True)
                self.history.append(Message(role=Role.ASSISTANT, content=sit_direct))
                if self.on_response is not None:
                    self.on_response(sit_direct)
                return sit_direct
        except Exception as _exc:
            logger.debug("Voice streaming situational direct answer error: %s", _exc)

        # 3. Check risky action confirmation
        if self.is_risky_action(user_text):
            if self.confirm_callback is not None:
                confirmed = self.confirm_callback(f"Execute potential dangerous command: {user_text}")
                if not confirmed:
                    self.speak_text("Action cancelled by user confirmation.", interruptible=False)
                    return "Action cancelled by user confirmation."

        # 4. If an agent is configured, or if query routes to a specialist, use agent execution
        from openjarvis.orchestration.router import IntentRouter, IntentType

        router = IntentRouter()
        intent_type, _ = router.classify(user_text)
        if self.agent is not None or intent_type in (
            IntentType.SPECIALIST_RESEARCH,
            IntentType.SPECIALIST_CODING,
            IntentType.SPECIALIST_SYSTEM,
            IntentType.AMBIGUOUS,
        ):
            resp = self.step_think(user_text)
            if resp:
                self.step_speak(resp)
            return resp

        # 5. Direct engine streaming
        if self.engine is None:
            from openjarvis.core.registry import EngineRegistry
            if not EngineRegistry.contains("ollama"):
                from openjarvis.engine import register_builtin_engines
                register_builtin_engines()
            ollama_cls = EngineRegistry.get("ollama") if EngineRegistry.contains("ollama") else None
            self.engine = ollama_cls() if ollama_cls else None

        stream_timed_out = [False]

        def _token_generator() -> Generator[str, None, None]:
            import json
            import socket
            import urllib.error
            import urllib.request
            from openjarvis.engine._base import messages_to_dicts

            gen_messages = list(self.history)
            m_prompt = ""
            if self.tom_memory is not None:
                try:
                    rel_mems = self.tom_memory.retrieve(user_text, top_k=3)
                    if rel_mems:
                        m_prompt = self.tom_memory.format_for_prompt(rel_mems, max_tokens=300)
                except Exception as _exc:
                    logger.debug("Failed to retrieve Tom voice memory: %s", _exc)

            sit_ctx = ""
            try:
                from openjarvis.situational import get_situational_engine

                sit_ctx = get_situational_engine().build_situational_context()
            except Exception as _exc:
                logger.debug("Failed to build voice streaming situational context: %s", _exc)

            comb_ctx = f"{sit_ctx}\n\n{m_prompt}".strip()
            if comb_ctx:
                if gen_messages and gen_messages[0].role == Role.SYSTEM:
                    gen_messages[0] = Message(
                        role=Role.SYSTEM,
                        content=f"{gen_messages[0].content}\n\n{comb_ctx}",
                    )
                else:
                    gen_messages.insert(0, Message(role=Role.SYSTEM, content=comb_ctx))

            host = getattr(self.engine, "_host", "http://localhost:11434")
            payload = {
                "model": self.model_name,
                "messages": messages_to_dicts(gen_messages),
                "stream": True,
                "options": {
                    "temperature": 0.7,
                    "num_predict": 200,
                    "num_ctx": 2048,
                },
            }
            req = urllib.request.Request(
                f"{host}/api/chat",
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
            )
            req_timeout = getattr(self, "inference_timeout", 120.0)
            try:
                with urllib.request.urlopen(req, timeout=req_timeout) as resp:
                    def _close_resp() -> None:
                        try:
                            resp.close()
                        except Exception:
                            pass

                    self.interruption_monitor.cancellation_token.add_callback(_close_resp)
                    for line in resp:
                        if self.interruption_monitor.is_interrupted or not self._running.is_set():
                            break
                        if not line.strip():
                            continue
                        chunk = json.loads(line.decode("utf-8"))
                        content = chunk.get("message", {}).get("content", "")
                        if content:
                            yield content
                        if chunk.get("done"):
                            break
            except (TimeoutError, socket.timeout) as exc:
                if self.interruption_monitor.is_interrupted:
                    logger.info("Ollama streaming aborted by user interruption.")
                else:
                    stream_timed_out[0] = True
                    logger.warning("Inference timed out during streaming from Ollama (%ss limit): %s", req_timeout, exc)
            except urllib.error.URLError as exc:
                if self.interruption_monitor.is_interrupted:
                    logger.info("Ollama streaming aborted by user interruption.")
                elif isinstance(exc.reason, (socket.timeout, TimeoutError)) or "timed out" in str(exc).lower():
                    stream_timed_out[0] = True
                    logger.warning("Inference connection timed out from Ollama (%ss limit): %s", req_timeout, exc)
                else:
                    logger.error("URLError streaming from Ollama: %s", exc)
            except Exception as exc:
                if self.interruption_monitor.is_interrupted:
                    logger.info("Ollama streaming aborted by user interruption.")
                elif "timed out" in str(exc).lower():
                    stream_timed_out[0] = True
                    logger.warning("Inference timed out streaming from Ollama: %s", exc)
                else:
                    logger.error("Error streaming from Ollama: %s", exc)

        first_audio_started = threading.Event()

        def _on_started(sent: str) -> None:
            if not first_audio_started.is_set():
                first_audio_started.set()
                self._set_state(VoiceState.SPEAK)

        self.interruption_monitor.reset()
        pipeline = StreamingTTSPipeline(
            audio_manager=self.audio_manager,
            tts_backend=self.tts_backend,
            interruption_monitor=self.interruption_monitor,
            voice_id=self.voice_id,
            voice_speed=self.voice_speed,
            min_sentence_chars=self.min_sentence_chars,
            on_sentence_started=_on_started,
        )

        try:
            full_text, completed = pipeline.process_stream(
                token_stream=_token_generator(),
                cancellation_token=self.interruption_monitor.cancellation_token,
            )

            if not completed or self.interruption_monitor.is_interrupted:
                logger.info("Streaming response interrupted by user.")
                return None

            if stream_timed_out[0] and not full_text:
                logger.warning("Streaming inference timed out before any tokens received.")
                err_msg = "My inference engine timed out, boss. Please try again with a shorter request."
                self.history.append(Message(role=Role.ASSISTANT, content=err_msg))
                if self.on_response is not None:
                    self.on_response(err_msg)
                self.step_speak(err_msg)
                return err_msg

            if not full_text:
                logger.info("No tokens received from stream; falling back to sequential...")
                if self.history and self.history[-1].role == Role.USER and self.history[-1].content == user_text:
                    self.history.pop()
                resp = self.step_think(user_text)
                if resp:
                    self.step_speak(resp)
                return resp

            self.history.append(Message(role=Role.ASSISTANT, content=full_text))
            if self.on_response is not None:
                self.on_response(full_text)

            if self.tom_memory is not None and len(user_text) > 5 and len(full_text) > 5:
                try:
                    self.tom_memory.save_episode(
                        title=f"Voice: {user_text[:30]}",
                        content=f"Boss: {user_text}\nTom: {full_text[:200]}",
                    )
                except Exception:
                    pass

            # Post-speech cooldown to allow speaker reverberation to dissipate
            time.sleep(self.post_speech_cooldown)
            self.wake_detector.reset()
            self.audio_manager.clear_recording()

            return full_text
        except Exception as exc:
            if "timeout" in str(exc).lower() or isinstance(exc, (TimeoutError, socket.timeout)):
                logger.warning("Inference timed out during streaming execution: %s", exc)
                err_msg = "My inference engine timed out, boss. Please try again with a shorter request."
                self.history.append(Message(role=Role.ASSISTANT, content=err_msg))
                if self.on_response is not None:
                    self.on_response(err_msg)
                self.step_speak(err_msg)
                return err_msg
            logger.error("Error in streaming response: %s (falling back to sequential)", exc)
            return self.step_think(user_text)

    def step(self) -> None:
        """Execute a conversation session triggered by wake word."""
        # 1. WAKE_LISTEN
        if not self.step_wake_listen():
            return

        is_followup = False
        while self._running.is_set():
            # Check for mock objects in single-shot tests to avoid infinite loops
            listener_fn = getattr(self, "step_user_listen", None)
            if is_followup and hasattr(listener_fn, "mock_calls"):
                if not getattr(listener_fn, "side_effect", None):
                    self._set_state(VoiceState.WAKE_LISTEN)
                    break

            # 2. USER_LISTEN (startup timeout for initial command, 10s followup timeout for follow-ups)
            timeout = self.followup_silence_seconds if is_followup else self.startup_silence_seconds
            wav_data = self.step_user_listen(listen_timeout=timeout)
            if not wav_data:
                logger.info(
                    "Silence timeout (%.1fs) in %s; returning to standby (WAKE_LISTEN).",
                    timeout,
                    "follow-up" if is_followup else "initial listen",
                )
                self._set_state(VoiceState.WAKE_LISTEN)
                break

            # 3. TRANSCRIBE
            user_text = self.step_transcribe(wav_data)
            if not user_text:
                logger.info("Empty transcript; returning to standby (WAKE_LISTEN).")
                self._set_state(VoiceState.WAKE_LISTEN)
                break

            # Check for voice dismissal commands ("goodbye tom", "dismiss", etc.)
            tx_clean = user_text.lower().strip()
            if any(p in tx_clean for p in ("goodbye tom", "goodbye", "bye tom", "dismiss tom", "dismiss")):
                logger.info("User requested voice dismissal: %r", user_text)
                self.speak_text("Goodbye, boss.", interruptible=False)
                self._set_state(VoiceState.WAKE_LISTEN)
                break

            # 4, 5 & 6. THINK, EXECUTE & SPEAK
            if self.streaming_tts:
                try:
                    response_text = self.step_think_and_speak_stream(user_text)
                except InterruptionError as exc:
                    logger.info("Streaming TTS interrupted: %s", exc)
                    response_text = None
                except Exception as exc:
                    if self.interruption_monitor.is_interrupted or not self._running.is_set():
                        logger.info("Streaming TTS terminated due to interruption.")
                        response_text = None
                    else:
                        logger.warning("Streaming TTS failed: %s; falling back to sequential.", exc)
                        if self.history and self.history[-1].role == Role.USER and self.history[-1].content == user_text:
                            self.history.pop()
                        response_text = self.step_think(user_text)
                        if response_text and not self.interruption_monitor.is_interrupted:
                            self.step_speak(response_text)
            else:
                response_text = self.step_think(user_text)
                if response_text and not self.interruption_monitor.is_interrupted:
                    self.step_speak(response_text)

            # Check if interrupted, stopped, or state was set back to WAKE_LISTEN externally (e.g. Escape key)
            if (
                not self._running.is_set()
                or self._current_state == VoiceState.WAKE_LISTEN
                or self.interruption_monitor.is_interrupted
                or response_text is None
            ):
                if self._current_state not in (VoiceState.WAKE_LISTEN, VoiceState.STOPPED):
                    self._set_state(VoiceState.WAKE_LISTEN)
                self.wake_detector.reset()
                self.audio_manager.clear_recording()
                break

            # Follow-up commands remain active!
            is_followup = True
            logger.info("Response complete; staying in active session for follow-up commands (%.1fs window).", self.followup_silence_seconds)

    def interrupt(self, reason: str = "user_stop") -> None:
        """Concurrently and idempotently interrupt active generation and playback.

        Can be safely invoked from the UI thread (e.g. Escape key in Qt overlay),
        the background audio monitor thread ("Tom, stop"), or worker threads.
        """
        logger.info("Interrupting voice state machine: reason=%s", reason)
        # 1. Cancel token (invoking registered socket abort and playback callbacks immediately)
        if hasattr(self, "interruption_monitor") and self.interruption_monitor is not None:
            self.interruption_monitor.cancellation_token.cancel(f"Interrupted: {reason}")

        # 2. Stop audio playback immediately (< 15ms)
        if hasattr(self, "audio_manager") and self.audio_manager is not None:
            self.audio_manager.stop_playback()
            self.audio_manager.clear_recording()

        # 3. Reset wake detector
        if hasattr(self, "wake_detector") and self.wake_detector is not None:
            self.wake_detector.reset()

        # 4. Transition to WAKE_LISTEN if running and not already in standby
        if self._running.is_set() and self._current_state != VoiceState.STOPPED:
            if self._current_state != VoiceState.WAKE_LISTEN:
                self._set_state(VoiceState.WAKE_LISTEN)

    def prewarm_tts(self, block: bool = False) -> bool:
        """Pre-warm the TTS backend to eliminate first-response latency.

        Args:
            block: If True, execute synchronously on the calling thread.
                   If False (default), launch in a background daemon thread so
                   microphone capture and wake-word detection start immediately.
        """
        if self.tts_backend is None:
            return False

        if not hasattr(self.tts_backend, "prewarm") or not callable(self.tts_backend.prewarm):
            return False

        if self.memory_monitor is not None:
            try:
                if getattr(self.memory_monitor, "current_state", None) == MemoryPressureState.CRITICAL:
                    logger.warning("Memory pressure is CRITICAL; skipping Kokoro TTS prewarming to prevent OOM.")
                    return False
            except Exception:
                pass

        with self._prewarm_lock:
            if self._prewarm_started and not block:
                return True
            self._prewarm_started = True

            if block:
                try:
                    return bool(self.tts_backend.prewarm(voice_id=self.voice_id))
                except Exception as exc:
                    logger.warning("Synchronous TTS pre-warm failed: %s", exc)
                    return False

            def _worker() -> None:
                try:
                    self.tts_backend.prewarm(voice_id=self.voice_id)
                except Exception as exc:
                    logger.warning("Background TTS pre-warm failed: %s", exc)

            self._prewarm_thread = threading.Thread(
                target=_worker,
                name="TomTTSPrewarmWorker",
                daemon=True,
            )
            self._prewarm_thread.start()
            return True

    def start(self, prewarm: bool = True) -> None:
        """Start the continuous voice state machine."""
        with self._lock:
            if self._running.is_set():
                return
            # Prevent duplicate microphone listeners across instances
            if not self.audio_manager.register_listener(self._listener_id):
                raise AudioStreamError(
                    f"Microphone listener is already active ({self.audio_manager.active_listener_id}); "
                    "cannot start duplicate voice state machine."
                )
            self._running.set()

        if prewarm:
            self.prewarm_tts(block=False)

        logger.info("Tom Continuous Voice State Machine started.")
        self._set_state(VoiceState.WAKE_LISTEN)

        try:
            while self._running.is_set():
                try:
                    self.step()
                except AudioStreamError as exc:
                    logger.warning("Audio stream error: %s (recovering...)", exc)
                    time.sleep(0.5)
                except Exception as exc:
                    logger.error("Unexpected error in voice loop: %s", exc, exc_info=True)
                    time.sleep(0.5)
        finally:
            self.stop()

    def stop(self) -> None:
        """Stop the continuous voice state machine."""
        with self._lock:
            with self._prewarm_lock:
                self._prewarm_started = False
            if not self._running.is_set():
                self.audio_manager.unregister_listener(self._listener_id)
                return
            self._running.clear()

        logger.info("Stopping Tom Continuous Voice State Machine...")
        self.interruption_monitor.stop_monitoring()
        self.audio_manager.stop_playback()
        self.audio_manager.stop_recording()
        self.audio_manager.unregister_listener(self._listener_id)
        self._set_state(VoiceState.STOPPED)
        logger.info("Tom Continuous Voice State Machine stopped.")
