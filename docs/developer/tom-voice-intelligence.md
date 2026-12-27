# Phase 1B — Tom Voice Intelligence

## 1. Scope & Clean-Room Disclosure

This document covers **Tom Voice Intelligence**, Tom's modular, local-first voice session architecture (`src/openjarvis/speech/duplex_session.py`, `src/openjarvis/cli/voice_session_cmd.py`).

- **Upstream Research Reference:** `https://github.com/NVIDIA/personaplex` @ `5eaf65760b25b076478166b62a7b84c44bb81124` (MIT code; gated `nvidia/personaplex-7b-v1` weights under NVIDIA Open Model License Agreement + CC-BY-4.0).
- **Important:** Tom does **not** run PersonaPlex-7B on this CPU-only laptop and does **not** copy upstream source code or weights. This is an interruptible **half-duplex / near-duplex** local orchestrator designed for Tom's actual hardware.

### Benchmark-Driven Modular Model Selection

`LocalVoiceSessionController` is intentionally callback-decoupled (`stt_fn`, `llm_stream_fn`, `tts_fn`, `play_fn`). Existing local engines (**Faster-Whisper** CPU `int8` and **Kokoro TTS**) are treated strictly as **baselines**, not permanently locked final choices:

- **STT alternatives:** Evaluated for transcription accuracy, latency, CPU utilization, and RAM footprint.
- **TTS alternatives:** Evaluated for speech quality/intelligibility, generation speed, CPU utilization, and RAM footprint.
- **Reference test hardware:** Dell Latitude 3400, Intel Core i5-8265U, 8 GB RAM (`7.6 GiB` usable), Intel UHD 620, Parrot Security 7.5.
- **Policy:** Keep existing engines as baselines until reproducible benchmarks on this hardware justify a replacement. Do not claim improvements without measured results, and do not add heavyweight dependencies or cloud services without explicit approval.

---

## 2. Architecture Comparison: PersonaPlex vs. Tom

| PersonaPlex Concept | Tom Implementation | Difference or Limitation |
| :--- | :--- | :--- |
| Streaming speech input | Existing `FasterWhisperBackend` (CPU `int8`) + bounded chunk queue | Batch/segment STT rather than neural frame-level Mimi codec tokens |
| Speech generation | Existing `KokoroTTSBackend` + `StreamSentenceChunker` / `StreamingTTSPipeline` | Sentence-level streaming handoff (not continuous neural waveform codec) |
| Turn-taking | `LocalVoiceSessionController` (callback-decoupled `stt_fn`, `llm_stream_fn`, `tts_fn`, `play_fn`) | Explicit `IDLE → TRANSCRIBING → THINKING → SPEAKING → INTERRUPTED/IDLE` states |
| Barge-in / Interruption | `SimpleCancellationToken` (zero-numpy mirror of `interruption.CancellationToken`) + queue drain | Cancels in-flight LLM/TTS and clears stale queued audio; not simultaneous neural listening+speaking |
| Voice conditioning | `voice_id` and `voice_speed` passed to local Kokoro TTS | No arbitrary voice cloning or audio-prompt speaker replication |
| Full duplex | **Not claimed on CPU-only hardware** | True neural full-duplex requires PersonaPlex-7B on a 16 GB+ VRAM NVIDIA GPU (see `personaplex-voice-backend.md`) |

---

## 3. Real Hardware Benchmark (Actual Laptop)

Measured on the target machine (`Intel Core i5-8265U`, 8 logical cores, `7.6 GiB RAM`, no NVIDIA GPU, Parrot Security 7.5, Python `3.13.5`) against local Ollama `qwen2.5:3b` (`num_predict=48`, `temperature=0.2`, proxy-free loopback `http://127.0.0.1:11434/api/generate`):

| Utterance | State | TTFT (ms) | First Sentence (ms) | Total (ms) | Output Chars |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `en_1` | COLD | `18,322.4` | `21,500.7` | `21,500.7` | `95` |
| `en_2` | WARM | `519.7` | `3,569.2` | `3,569.2` | `104` |
| `en_3` | WARM | `535.3` | `4,962.8` | `4,962.8` | `140` |
| `en_4` | WARM | `679.1` | `2,999.7` | `2,999.7` | `74` |
| `te_1` (Telugu) | WARM | `2,407.1` | `6,128.9` | `10,437.7` | `34` |

**Key Findings:**
- **Warm English-only median (`n=3`):** `ttft=535.3 ms`, `first_sentence=3,569.2 ms`, `total=3,569.2 ms`.
- **Combined warm median (`n=4`, 3 EN + 1 TE):** `ttft=607.2 ms`, `first_sentence=4,266.0 ms`, `total=4,266.0 ms`.
- Keeping Ollama warm avoids the **18.3s cold-start TTFT penalty** (~34× faster warm English TTFT).
- For multi-sentence **Telugu (`te_1`)**, sentence-streaming saved **4,308.8 ms** before starting output (`6,128.9 ms` vs `10,437.7 ms`). Single-sentence English replies naturally complete at their first sentence boundary.
- Telugu TTFT on `qwen2.5:3b` (`2,407.1 ms`) is ~4× slower than English (`519.7–679.1 ms`).
- **Live microphone STT/Kokoro E2E timing:** `NOT RUN` in automated headless verification; reported honestly rather than estimated.

---

## 4. Multilingual Flow & Honest Limitations

`LanguageFlowPolicy` detects Unicode script (Telugu `te`, Devanagari `hi`, Japanese `ja`, CJK `zh`) or preserves Whisper's detected language:

- **English (`en`), Hindi (`hi`), Spanish (`es`), French (`fr`), Italian (`it`), Portuguese (`pt`), Japanese (`ja`), Mandarin (`zh`):** supported by Kokoro TTS (`KOKORO_SUPPORTED_LANGS`).
- **Telugu (`te`):** preserved through STT and LLM without silent translation; **Kokoro 0.9.x does NOT ship a Telugu G2P pipeline**, so `tts_language_supported=False` and Tom emits a warning recommending text output instead of mangling Telugu audio.

---

## 5. Security & Privacy Guarantees

- **Zero audio persistence by default:** `persist_audio=True` raises `VoiceSessionPolicyError`.
- **Zero cloud fallback:** `allow_cloud_fallback=True` raises `VoiceSessionPolicyError`.
- **Redacted buffers:** `BoundedAudioQueue.__repr__` and `__str__` never emit raw audio bytes (`audio=<redacted>`).
- **Bounded resources:** Default `5 MiB` audio cap (`20 MiB` ceiling), `32` queue chunks (`256` ceiling), `drop_oldest` or `reject` backpressure, `30s` turn timeout, `600s` session timeout, and `BoundedSemaphore(1)` single-turn concurrency cap.
- **Untrusted speech boundary:** Transcripts pass through fail-closed `BoundaryGuard(mode="redact", enabled=True, require_scanners=True)`, `CredentialStripper`, local path masking (`<user_home>`), and `<untrusted_content source="local_voice_stt" data_type="transcript">` framing.

---

## 6. CLI Usage

```bash
# Honest capability & privacy status
jarvis voice-session status
jarvis voice-session status --json

# STT vs Kokoro TTS language support matrix
jarvis voice-session languages
jarvis voice-session languages --json

# Validate voice/speed/language/endpoint-ms config
jarvis voice-session check-config --voice bm_george --speed 1.0 --language te
```

---

## 7. Wake-Word Investigation & STT Observations

- **Existing implementation (`src/openjarvis/speech/wakeword.py`):**
  - `LocalHeyTomDetector` uses synthetic sine-wave reference templates (`550 Hz`, `2100 Hz`, `4000 Hz` bursts) in a 1.0s sliding NumPy window. Because real human speech does not match synthetic pure-tone templates across speakers/distances/noise, this heuristic explains earlier missed detections and false activations.
  - `NeuralHeyTomDetector` is a compact streaming PyTorch CNN over 40-bin log-mel filterbanks (1.0s sliding window, local weights `models/wakeword/hey_tom_v0.1.pt`).
- **Recommendation:** Keep a dedicated lightweight local wake-word detector instead of PersonaPlex-7B (far lower CPU/RAM footprint). Do **not** add a new mandatory wake-word dependency in Phase 1B; collect physical mic positive/negative recall trials for `NeuralHeyTomDetector` separately.
- **STT observation (`src/openjarvis/speech/faster_whisper.py`):** `FasterWhisperBackend.transcribe()` writes bytes to a temp file (unlinked in `finally:`) and returns `segments` + `info`. Tuning `vad_filter`/confidence gating should only be applied after measuring against a labeled physical-mic corpus.
