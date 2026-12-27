<div align="center">

# Tom Personal AI Assistant

**Local-First Personal AI Assistant with Multi-Agent Orchestration, Voice Pipeline & Hardened Tool Execution**

*Privacy-conscious, CPU-viable personal AI combining Faster-Whisper STT, Kokoro TTS, Ollama local LLMs, SQLite FTS5 memory, and Rust/PyO3 native acceleration.*

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Upstream: Apache-2.0](https://img.shields.io/badge/Upstream-Apache--2.0-lightgrey.svg)](LICENSE-APACHE-2.0)
[![Python 3.10–3.13](https://img.shields.io/badge/Python-3.10--3.13-blue.svg)](https://www.python.org/)
[![Rust 1.89+](https://img.shields.io/badge/Rust-1.89%2B-orange.svg)](https://www.rust-lang.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.110%2B-009688.svg)](https://fastapi.tiangolo.com/)
[![GitHub Repo](https://img.shields.io/badge/GitHub-Tom--Personal--AI--Assistant-181717.svg)](https://github.com/nani-a11y/Tom-Personal-AI-Assistant)

[Architecture](#architecture) • [Features](#features) • [Voice Pipeline](#voice-pipeline) • [Security](#security-architecture) • [Installation](#installation--configuration) • [Testing](#testing) • [Roadmap](#roadmap)

</div>

---

> [!IMPORTANT]
> **Experimental Status Notice:** **Tom Personal AI Assistant** is under active pre-release engineering. Core local inference, speech transcription/synthesis, SQLite memory, and security execution boundaries are implemented, while **"Hey Tom" hands-free wake-word recognition remains experimental and is NOT production-ready** for unattended daily use.

---

## Overview & Vision

**Tom Personal AI Assistant** is a modular, local-first personal AI assistant designed to run on modest consumer hardware without requiring cloud-hosted inference for core voice and reasoning workflows.

Built upon the extensible [OpenJarvis](LICENSE-APACHE-2.0) foundation, Tom Personal AI Assistant integrates:
- **Local speech I/O** (Faster-Whisper STT + Kokoro TTS + PipeWire audio management)
- **Local LLM reasoning** through Ollama (`qwen2.5:3b`, `llama3.2:3b`)
- **Multi-agent orchestration** with specialized agent templates and managed-agent routes
- **Persistent SQLite FTS5 memory** and RAM-pressure monitoring with hysteresis
- **Defense-in-depth tool execution** with `shell=False` command boundaries, process-group isolation, and fail-closed human confirmation gates

---

## Features

| Category | Capability | Status | Details |
| :--- | :--- | :---: | :--- |
| **Voice & Wake-Word** | Streaming "Hey Tom" wake-word detection (`NeuralHeyTomDetector` + `LocalHeyTomDetector` fallback) | 🟡 **Experimental** | PyTorch CNN (`168,913` params) achieved 100% hard-negative rejection in synthetic streaming tests, but 41.7% unseen-speaker recall at `0.05` threshold. **Not production-ready.** |
| **Speech-to-Text** | Offline transcription via Faster-Whisper (`base`, CPU `int8`) | 🟢 **Implemented** | Low-footprint local STT with pre-roll speech capture. |
| **Text-to-Speech** | Local neural synthesis via Kokoro TTS (`bm_george`) | 🟢 **Implemented** | Includes prewarming and barge-in interruption support. |
| **Local LLM Serving** | Offline inference via Ollama (`qwen2.5:3b`, `llama3.2:3b`) | 🟢 **Implemented** | Zero-cloud default; optional cloud adapters supported. |
| **Multi-Agent Orchestration** | Task routing, specialist agent templates, and managed agents | 🟢 **Implemented** | Supports tool-calling loops and SSE streaming. |
| **Memory Architecture** | SQLite FTS5 persistent memory with pure-Python fallback | 🟢 **Implemented** | Optional FAISS / BM25 / ColBERT memory extras available. |
| **Resource Monitoring** | Memory-pressure monitoring with configurable hysteresis | 🟢 **Implemented** | Prevents state oscillation on 8 GB RAM hosts. |
| **Tool & Automation** | Local command execution, desktop automation (foundation), and workflows | 🟡 **Foundation / Implemented** | Core execution implemented; desktop control foundation guarded by `PermissionManager` (live Wayland/macOS/Windows backends deferred). |
| **API & Server** | FastAPI + Uvicorn server with SSE streaming and auth middleware | 🟢 **Implemented** | Enforces `AuthMiddleware` and `CapabilityPolicy`. |
| **Security Controls** | `shell=False` execution, process-group reaping, env sanitization | 🟢 **Implemented** | Audited to eliminate managed-agent confirmation bypasses. |
| **Audio Recovery** | Teardown race fixes, circular pre-roll buffer, barge-in monitoring | 🟡 **Validation Ongoing** | Core race fixes verified; extended hot-plug stress tests pending. |
| **Native Acceleration** | Rust workspace (`rust/crates/`) exposed via PyO3 (`openjarvis_rust`) | 🟢 **Implemented** | Modular crates for core, memory, security, and tools. |

---

## Architecture

```mermaid
flowchart LR
    U(["User"]) -->|"Voice / Text"| VI["Audio Capture &<br/>Wake-Word Gate"]
    VI -->|"Pre-Rolled Audio"| STT["Speech-to-Text<br/>(Faster-Whisper)"]
    STT -->|"Transcribed Query"| AO["Agent Orchestration<br/>& Context Memory"]
    AO -->|"Inference"| LLM["Local LLM<br/>(Ollama)"]
    AO -->|"Confirmed Action"| SEC["Security Gate<br/>(shell=False / Policy)"]
    SEC -->|"Result"| AO
    LLM -->|"Response Text"| TTS["Text-to-Speech<br/>(Kokoro TTS)"]
    TTS -->|"Audio + Barge-In"| U
```

### Subsystem Layout

- `src/openjarvis/speech/` — Audio streaming (`PipeWire`/PortAudio), `WakeWordDetector`, `NeuralHeyTomDetector`, `LocalHeyTomDetector`, Faster-Whisper STT, Kokoro TTS, and voice state machine.
- `src/openjarvis/orchestration/` & `src/openjarvis/agents/` — Multi-agent orchestration, routing, and agent templates.
- `src/openjarvis/prompt/` — System prompt builders (`builder.py`, `tom.py`).
- `src/openjarvis/memory/` — SQLite FTS5 persistence (with pure-Python fallback) and optional vector/BM25 stores.
- `src/openjarvis/security/` & `src/openjarvis/tools/` — `CommandExecutor(shell=False)`, credential stripping, taint/guardrail checks, and capability policies.
- `src/openjarvis/server/` — FastAPI app, SSE managed-agent routes, and `AuthMiddleware`.
- `rust/` — 17-crate Rust workspace compiled with `maturin` and `PyO3`.

---

## Technology Stack

| Layer | Technologies |
| :--- | :--- |
| **Languages** | Python (`>=3.10,<3.14`), Rust (`>=1.89`, PyO3 `0.29`) |
| **Local LLMs** | Ollama (`qwen2.5:3b`, `llama3.2:3b`) |
| **Speech & Audio** | Faster-Whisper, Kokoro TTS, PyTorch, PipeWire / PortAudio (`sounddevice`, `soundfile`) |
| **API & Streaming** | FastAPI, Uvicorn, Pydantic v2, Server-Sent Events (SSE) |
| **Storage** | SQLite (FTS5), optional FAISS / BM25 / ColBERT |
| **Tooling & CI** | `uv`, `maturin`, `pytest`, `ruff`, `cargo clippy`, `bandit`, `pip-audit` |

---

## Agent Capabilities, Voice Pipeline & Memory

- **Agent Capabilities:** Supports interactive CLI chat, voice hands-free/push-to-talk modes, managed agents over SSE, scheduled routines, and desktop automation governed by tiered permissions (`READ_ONLY`, `REVERSIBLE`, `DESTRUCTIVE`).
- **Voice Pipeline:** Uses a circular pre-roll buffer (~320 ms) to preserve speech onset, calibrated RMS speech gating, and playback interruption monitoring so users can interrupt TTS output naturally.
- **Local LLM Support:** Configured out of the box for Ollama (`http://127.0.0.1:11434`). Models are pulled separately by the user (`ollama pull qwen2.5:3b`, `ollama pull llama3.2:3b`).
- **Memory Architecture:** Persists structured memory in SQLite with FTS5 full-text indexing and automatic pure-Python fallback when native extensions are absent, paired with a RAM-pressure monitor using hysteresis to avoid threshold flapping on 8 GB systems.

---

## Security Architecture

Tom Personal AI Assistant enforces fail-closed security boundaries across all local and API-driven execution paths:

1. **Non-Shell Execution (`shell=False`):** `shell_exec` and `CommandExecutor` tokenize commands via `shlex.split` and execute argument vectors directly without `/bin/sh -c`, blocking subshell chaining and command injection.
2. **Process-Group Isolation:** Child processes run in isolated sessions (`start_new_session=True`); timeouts terminate and reap the entire process group (`os.killpg`).
3. **No Confirmation Bypasses:** Sensitive tools (`requires_confirmation=True`) fail closed when `confirm_callback` is missing—including in managed-agent SSE streaming routes.
4. **Authentication & Capability Policies:** FastAPI routes support `AuthMiddleware` via `OPENJARVIS_API_KEY` and fine-grained `CapabilityPolicy` controls.
5. **Channel & Input Hardening:** Desktop/messaging bridges validate handles and sanitize payloads before dispatch.

See [SECURITY.md](SECURITY.md) for vulnerability reporting and security boundaries.

---

## Installation & Configuration

### Prerequisites
- **Python:** `3.10`–`3.13` (`3.12` or `3.13` recommended)
- **Package Manager:** [`uv`](https://docs.astral.sh/uv/)
- **Rust Toolchain:** `1.89+` (for building `openjarvis_rust`)
- **Voice Extras (Linux):** `espeak-ng`, PortAudio/PipeWire development libraries, and [Ollama](https://ollama.com)

### 1. Clone & Install Dependencies
```bash
git clone https://github.com/nani-a11y/Tom-Personal-AI-Assistant.git
cd Tom-Personal-AI-Assistant

# Install core + dev + server dependencies
uv sync --extra dev --extra server

# Optional: install voice & desktop audio extras
uv sync --extra dev --extra server --extra desktop --extra voice

# Build the Rust/PyO3 native extension
uv run maturin develop --manifest-path rust/crates/openjarvis-python/Cargo.toml
```

### 2. Pull Local Models (User-Obtained)
```bash
ollama pull qwen2.5:3b
ollama pull llama3.2:3b
```
*(Faster-Whisper and Kokoro TTS weights are fetched automatically from their official upstream repositories on first use; see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).)*

### 3. Configure Environment
```bash
cp .env.example .env
# Edit .env and configs/openjarvis/config.toml as needed (never commit .env)
```

---

## Testing

Run the offline Python test suite, linter, and Rust workspace checks:

```bash
# Lint & formatting
uv run ruff check src/ tests/
uv run ruff format --check src/ tests/

# Python unit & integration tests (offline)
uv run pytest tests/ -q -m "not live and not cloud and not hub"

# Rust workspace lint & tests
cd rust && cargo clippy --workspace --all-targets -- -D warnings && cargo test --workspace
```

---

## Hardware Requirements & Development Baseline

Engineering baselines were measured on CPU-only consumer hardware:
- **CPU:** Intel Core i5-8265U (4C / 8T)
- **RAM:** 8 GB
- **GPU:** Intel UHD 620 (integrated; inference runs on CPU)
- **OS / Audio:** Linux with PipeWire

> **Performance Note:** End-to-end voice latency on CPU-only 8 GB hardware is substantial (tens of seconds per full LLM + TTS turn depending on prompt length). Faster CPUs or GPUs significantly improve responsiveness.

---

## Limitations & Roadmap

### Current Limitations
- **Experimental Wake-Word:** `NeuralHeyTomDetector` currently achieves 41.7% unseen-speaker recall in synthetic streaming evaluations and requires expanded multi-speaker training data before production use.
- **CPU Latency:** Local 3B LLM inference on CPU-only 8 GB systems is not real-time conversational speed.
- **Audio Device Hot-Swap:** Extended unattended soak testing and USB/Bluetooth audio device recovery validation are ongoing.

### Roadmap
- [ ] **Wake-Word Generalization:** Expand multi-speaker dataset diversity and evaluate pretrained speech embeddings.
- [ ] **Concurrency & Stress Testing:** Validate overlapping API, tool, and voice workloads under 8 GB RAM limits.
- [ ] **Memory & Audio Device Recovery:** Soak-test RAM pressure backpressure and PipeWire disconnect/reconnect recovery.
- [ ] **Continuous Operation Validation:** Multi-hour unattended stability and leak testing.

---

## Contributing

Contributions are welcome! Please read [CONTRIBUTING.md](CONTRIBUTING.md) and our [Code of Conduct](CODE_OF_CONDUCT.md) before opening a pull request.

---

## License

- **Tom Personal AI Assistant Extensions & Additions:** Licensed under the [MIT License](LICENSE) (`Copyright (c) 2026 nani-a11y`).
- **Upstream OpenJarvis Base:** Licensed under the [Apache License 2.0](LICENSE-APACHE-2.0).
- **Third-Party Packages & Models:** Governed by their respective licenses; see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
