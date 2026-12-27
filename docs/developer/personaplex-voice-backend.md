# PersonaPlex Local Voice Backend (Optional Phase 1 Foundation)

## 1. Overview

This document describes the optional, local-only **NVIDIA PersonaPlex** full-duplex voice backend foundation for **Tom Personal AI Assistant**.

- **Upstream Repository:** `https://github.com/NVIDIA/personaplex`
- **Inspected Commit:** `5eaf65760b25b076478166b62a7b84c44bb81124` (2026-12-27)
- **Model Weights:** `nvidia/personaplex-7b-v1` (gated Hugging Face repository)
- **Tom Role:** Tom remains the central personal assistant. PersonaPlex is an **optional voice backend** only; it never replaces Tom's conversation orchestration, memory, permissions, or tool authorization.
- **Default Status:** **Disabled by default.** Tom's existing local voice stack (`Faster-Whisper` + `Kokoro TTS` + `Ollama`) remains the default and recommended fallback.

---

## 2. Licensing & Model Access

Code and model weights have **separate licenses**:

| Artifact | License / Terms |
| :--- | :--- |
| Upstream code (`moshi-personaplex`) | **MIT License** (`moshi/pyproject.toml`) |
| Model weights (`nvidia/personaplex-7b-v1`) | **NVIDIA Open Model License Agreement** + **CC-BY-4.0** (gated on Hugging Face) |

Tom does **not**:
- Bundle, commit, cache, or redistribute model weights.
- Automatically accept model licenses.
- Bypass Hugging Face gated-model access.
- Automatically download model weights.

Users who wish to run PersonaPlex on compatible hardware must independently review and accept the license terms on Hugging Face (`https://huggingface.co/nvidia/personaplex-7b-v1`) and supply their own `HF_TOKEN` inside an isolated PersonaPlex environment.

---

## 3. Hardware Feasibility Assessment (Actual Machine)

Inspected host:

| Component | Detected Value |
| :--- | :--- |
| OS | Parrot Security 7.5 (`Linux 7.1.13+parrot7-amd64 x86_64`) |
| Python | `3.13.5` |
| CPU | `Intel(R) Core(TM) i5-8265U CPU @ 1.60GHz` (8 logical cores) |
| RAM | `7.6 GiB` total (`2.2 GiB` available during inspection), `8.8 GiB` swap |
| GPU | **No NVIDIA GPU** (`Intel UHD Graphics 620` integrated GPU only) |
| Audio | `HDA Intel PCH / ALC3204 Analog` (capture & playback present) |
| Ollama | `llama3.2:3b` (2.0 GB), `qwen2.5:3b` (1.9 GB) |

**Upstream Hardware Requirements:**
- Recommended: NVIDIA GPU with **16 GB+ VRAM** for `bf16` inference (~14–16.7 GB weights) and `libopus-dev` / `opus-devel`.
- Marginal: ~10–12 GB VRAM with `--cpu-offload` (`accelerate`) or community 4-bit quantization (higher latency).

**Feasibility Result:** **`infeasible`** on this CPU-only 7.6 GiB RAM host.  
PersonaPlex-7B was **not** executed or benchmarked on this machine because it cannot realistically run here without swapping or hanging. No theoretical latency numbers are claimed.

**Recommended Fallback:** Keep Tom's existing local voice stack (`faster_whisper + kokoro_tts + ollama`).

---

## 4. Dependency Isolation (Why Tom's `pyproject.toml` Is Unchanged)

Upstream `moshi-personaplex` (`5eaf65760b25b076478166b62a7b84c44bb81124`) pins tight legacy versions that conflict with Tom's active environment:

| Package | Tom's Active `.venv` | Upstream `moshi-personaplex` |
| :--- | :--- | :--- |
| `numpy` | `2.2.6` | `>= 1.26, < 2.2` |
| `torch` | `2.15.0+cpu` | `>= 2.2.0, < 2.5` |
| `aiohttp` | `3.14.3` | `>= 3.10.5, < 3.11` |
| `huggingface-hub` | `1.33.0` | `>= 0.24, < 0.25` |
| `safetensors` | `0.8.0` | `>= 0.4.0, < 0.5` |
| `sounddevice` | `0.5.6` | `== 0.5` |

Adding `moshi-personaplex` to Tom's `pyproject.toml` / `uv.lock` would break resolution for Tom's core environment. Instead:
- Tom's adapter (`src/openjarvis/speech/personaplex.py`) is **pure Python stdlib** (zero new dependencies, lazy-loaded, not eagerly imported by `openjarvis.speech` or `openjarvis.cli`).
- Users on compatible NVIDIA hardware install PersonaPlex into a **separate isolated virtualenv** (after installing system `libopus-dev` / `opus-devel`) and run `python -m moshi.server` bound strictly to loopback (`127.0.0.1`).

---

## 5. Security & Privacy Guarantees

- **Local-only:** Endpoints are validated to allow only `http`, `https`, `ws`, or `wss` on loopback (`127.0.0.1`, `::1`, `localhost`). Non-loopback hosts, embedded URL credentials, and cloud fallback are rejected (`PersonaPlexPolicyError`).
- **No ambient proxy inheritance or redirects:** Health probes use `urllib.request.ProxyHandler({})` and refuse all HTTP `3xx` redirects so a loopback service cannot redirect off-host.
- **No automatic recording or persistence:** `persist_audio=True` is rejected by policy; sessions require explicit user initiation and interactive TTY confirmation.
- **Bounded resources:** Audio buffer limit defaults to `5 MiB` (ceiling `20 MiB`), duration limit `30s` (ceiling `120s`), timeout `10s` (ceiling `60s`), and `max_concurrent_sessions=1`.
- **Untrusted speech boundary:** Transcripts pass through fail-closed `BoundaryGuard(mode="redact", require_scanners=True)`, `CredentialStripper`, local path masking (`<user_home>`), and `<untrusted_content source="personaplex_speech" type="transcript">` framing.
- **No direct tool access:** PersonaPlex cannot invoke shell, filesystem, network, or arbitrary Tom tools.
- **Honest status reporting:** Importing `moshi` never marks `inference_ready=True`; readiness requires feasible hardware, reachable loopback server, loaded model, and available audio devices.

---

## 6. CLI Usage

```bash
# Assess local hardware feasibility (read-only)
jarvis personaplex hardware
jarvis personaplex hardware --json

# Check multi-stage readiness (read-only; no downloads)
jarvis personaplex status
jarvis personaplex status --endpoint http://127.0.0.1:8998 --json

# Validate endpoint, voice, and persona prompt config
jarvis personaplex check-config --endpoint http://127.0.0.1:8998

# Explicit session preflight (requires interactive TTY, --enable, feasible GPU, live server)
jarvis personaplex session --enable
```

---

## 7. Known Limitations & Follow-Up

- Live full-duplex WebSocket streaming/barge-in audio transport is **not** exercised in Phase 1 because no compatible NVIDIA GPU is available on this host.
- Real-world latency benchmarking comparing PersonaPlex vs `Faster-Whisper + Kokoro TTS + Ollama` requires a separate host with a 16 GB+ VRAM NVIDIA GPU.
- Agensi v1.0 skill package and the 9-tool runtime MCP contract are unchanged.
