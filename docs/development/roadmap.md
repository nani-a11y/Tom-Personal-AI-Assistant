# Roadmap & Project Specification

## Tom: Local-First Personal AI Assistant

**Tom** is an autonomous, local-first personal AI assistant built on the OpenJarvis framework. Operating strictly on personal hardware with zero mandatory cloud dependencies, Tom provides an intelligent, secure, and privacy-preserving companion that lives directly on the user's system.

---

## 1. Seven Essential Identity Features

These seven core capabilities define Tom's foundational identity and behavioral contract:

1. **Personal Identity & Personality**: Addresses the user as **"boss"**, communicates naturally with direct, honest opinions, and maintains professional, reliable demeanor without synthetic subservience or generic disclaimers.
2. **Long-Term Memory**: Retains persistent recall of important conversations, personal preferences, architectural decisions, and ongoing projects across restarts, with full user visibility and control.
3. **Intelligent Decision-Making**: Interprets user intent, plans complex multi-step tasks, and dynamically selects the most appropriate models and tools based on context, complexity, and available hardware resources.
4. **Voice Intelligence**: Hands-free **"Hey Tom"** local wake-word detection, continuous conversational state loop (`WAKE_LISTEN` → `USER_LISTEN` → `TRANSCRIBE` → `THINK` → `EXECUTE` → `SPEAK` → `WAKE_LISTEN`), natural STT/TTS, and the immediate audio/generation interrupt command **"Tom, stop"**.
5. **Task Execution**: Robust execution of reminders, calendar/cron scheduling, file management, terminal operations, coding workflows, and multi-step autonomous pipelines.
6. **Situational Awareness**: Real-time temporal and environmental understanding — current time, date, active user activity, task execution status, and host system resource constraints (RAM, CPU, battery).
7. **Privacy & Security**: Absolute local-first boundary enforcement, user-auditable and editable memory stores, mandatory permission gates for sensitive actions (destructive operations, terminal commands, network access), and secure local credential handling.

---

## 2. Seven Approved Advanced Features (Long-Term Vision)

Approved capabilities that define the advanced horizons of Tom's evolutionary roadmap:

1. **Computer Vision**: Multimodal visual perception to understand images, desktop screenshots, document scans, and connected camera inputs using lightweight local vision models.
2. **Computer Control**: Direct desktop interaction — clicking UI elements, typing, window management, and application workflow orchestration, guarded by strict confirmation gates and immediate abort safeguards.
3. **Smart Environment**: Seamless integration with local smart-home protocols and automation systems (Home Assistant, local MQTT, smart plugs/lights).
4. **Proactive Intelligence**: Autonomous background analysis to identify upcoming tasks, scheduling conflicts, approaching deadlines, and recommend useful actions before being asked.
5. **Multi-Agent Intelligence**: Central orchestration coordinating specialized domain subagents:
   - *Cybersecurity Agent*: Local vulnerability scanning, log auditing, network monitoring, and system hardening.
   - *Programming Agent*: Code synthesis, refactoring, test execution, and repository maintenance.
   - *Research Agent*: Deep multi-source document ingestion, cross-referencing, and synthesis.
   - *Planning & System Admin Agents*: Architecture design and local system administration.
6. **Personal Navigation**: Offline maps, route planning, location-aware assistance, commuting alerts, and travel itinerary coordination.
7. **Predictive Assistance**: Behavioral pattern learning that identifies recurring user routines and prepares timely assistance while keeping all final execution decisions strictly under user control.

---

## 3. The 11-Phase Implementation Roadmap

The development of Tom progresses through 11 disciplined, verifiable phases designed to honor local resource limits (8 GB RAM / CPU-only laptop):

| Phase | Milestone / Focus | Status | Key Deliverables & Scope |
|:-----:|:------------------|:------:|:-------------------------|
| **Phase 1** | **Local Voice Foundation (Push-to-Talk)** | **Completed** | Faster-Whisper base int8 STT, Ollama `qwen2.5:3b`, Kokoro `bm_george` local TTS, `play_wav` audio output, unit test suite (`test_tom_voice.py`), and one-click launcher `run_tom.sh`. |
| **Phase 2** | **Hands-Free Voice Intelligence & Wake Word** | **Completed** | Local "Hey Jarvis" wake-word detection (openWakeWord / ONNX), continuous voice state machine (`WAKE_LISTEN` → `USER_LISTEN` → `TRANSCRIBE` → `THINK` → `EXECUTE` → `SPEAK` → `WAKE_LISTEN`), sentence-streaming TTS with Kokoro, and asynchronous "Tom, stop" interruption monitor. |
| **Phase 3** | **Core Identity & Persona Tuning** | **Completed** | Tom canonical persona prompt, addressing user as "boss", natural conversational tone, direct and honest opinions (rejecting bad decisions with better alternatives), ambiguity clarification, action honesty, and voice/text parity with comprehensive test suite (`test_tom_persona.py`). |
| **Phase 4** | **Long-Term Memory & Context Continuity** | **Completed** | Local-first SQLite + FTS5 full-text BM25 memory architecture across 4 pillars (`user_profile`, `project`, `episodic`, `active_context`). Zero-dependency pure Python fallback for SQLite FTS5. Strict sensitive credential exclusion gate (blocking passwords/tokens). Upsert & deduplication semantics. Automatic pre-generation context injection within 2,048-token context ceiling. Voice state machine & text chat REPL parity with `/remember` and `/memory` CLI management commands. Comprehensive 22-test verification suite (`test_tom_memory.py`). |
| **Phase 5** | **Situational Awareness & Temporal Context** | **Completed** | Real-time temporal reasoning (`DateTimeInfo`, relative date calculation, timezone/offset awareness, deadline tracking), safe read-only host metrics (`SystemHealth`: CPU, RAM, disk, battery, sanitized top processes), task & deadline integration with `SchedulerStore`, project continuity via `TomMemory` ("Where did we stop with Tom?"), compact briefing injection (<150 tokens) within 2,048-token context ceiling, deterministic fast-path query interception, voice state machine & text chat REPL parity (`/time`, `/system`, `/task`, `/status`), and 21-test verification suite (`test_situational_awareness.py`). |
| **Phase 6** | **Task Execution & Local Automation** | **Completed** | Persistent background reminders (one-time, intervals, daily/weekly recurring, restart survival, missed reminder recovery, duplicate suppression, desktop `notify-send`), task lifecycle CRUD, execution tracking and run logging in SQLite `task_run_logs` preserving priority & deadlines, safe local file operations (list, read, mkdir, write, move, confirmation-gated delete, path traversal protection, sensitive credential blocking), controlled terminal execution (strict binary allowlist, dangerous pattern rejection, timeout enforcement, output capping, non-root enforcement), 3-tier permission model (`READ_ONLY`, `REVERSIBLE`, `DESTRUCTIVE`), voice/text parity with ambiguity clarification, CLI commands (`/remind`, `/file`, `/exec`, enhanced `/task`), and 29-test verification suite (`test_automation.py`). |
| **Phase 7** | **Privacy, Security & Permission Guardrails** | **Completed** | Full local-first data protection, single source of truth credential exclusion across memory & logs (JWT, Anthropic, OpenAI, AWS, GitHub PATs, Stripe, SSH/PGP keys, DB URLs), memory inspection/update/deletion & FTS5 search index rebuild synchronization, narrow working-directory roots preventing ambient $HOME exposure, descriptor-relative filesystem TOCTOU protection (`dir_fd`, `O_NOFOLLOW`, `O_DIRECTORY`), Git `textconv` and external helper neutralization, untrusted content encapsulation (`<untrusted_content>`), hardened hands-free voice confirmation rejecting ambiguous/hesitant speech, and 10-test verification suite (`test_tom_phase7_guardrails.py`). |
| **Phase 8** | **Multi-Agent Intelligence & Orchestration** | **Completed** | Central Tom Core coordinator, single-model sequential subagent execution (reusing Ollama `qwen2.5:3b`, `num_ctx=2048`), 3 specialist agents (`TomResearchAgent`, `TomCodingAgent`, `TomSystemAgent`), deterministic core services for Memory/Tasks/Security, minimal context handoff (<200 tokens), untrusted output containment (`<untrusted_content>`), exact-action confirmation for destructive actions, intermediate voice verbal acknowledgments, continuous cancellation monitor, CLI `/agents` command, and 24-test verification suite (`tests/orchestration/`). |
| **Phase 9** | **Computer Vision & Multimodal Understanding** | **Completed (Foundation)** | Unified local-only `LocalVisionService`, `jarvis vision` CLI (`status`, `describe`, `ask`, `diagram`, `ocr`, `screenshot`, `camera`), optional offline Tesseract OCR (`LocalOCRService`), diagram interpretation (Observed vs Inferred), consent-gated single-frame screenshot and webcam capture (reusing `ImageProcessor`, `SafeImageFileInterface`, `ScreenCaptureService`, `WebcamCaptureService`, `TomVisionAgent`), strict loopback-only enforcement (`trust_env=False`), untrusted-content framing, and concurrency limit of 1. Vision model weights and Tesseract remain optional manual installs; continuous webcam streaming is deferred. |
| **Phase 10** | **Computer Control & Desktop Automation** | **Completed (Foundation)** | Unified `DesktopControlService` & lazy `jarvis desktop` CLI (`status`, `windows`, `click`, `type`, `switch-window`) composing `DesktopAuthorizationGate`, `DesktopActionController`, and `DesktopWindowManager` alongside existing `DesktopVisualGroundingService` and `PortalRemoteDesktopBackend`. Adds conservative rate limiting (20 ops/min), sensitive-target blocking, redacted action previews, redacted ApprovalStore text persistence, `CancellationToken` sequence aborts, untrusted window-title framing, and honest Wayland/platform limitation reporting. Arbitrary window switching on live Wayland/X11 and macOS/Windows backends remain deferred. |
| **Phase 11** | **Smart Environment, Personal Navigation & Predictive Assistance** | **Completed (Foundation)** | Local-first `jarvis environment` CLI over existing `openjarvis.environment` (`HomeAssistantProvider`, `EnvironmentAuthorizationGate`), offline `jarvis navigation` CLI over `openjarvis.navigation` (`OfflineNavigationProvider`, `LocationAuthorizationGate`), and deterministic explainable `openjarvis.proactive` (`PredictiveAssistanceService`, `jarvis proactive` CLI) with deadline/conflict/overdue/recurring detection, sensitive-data exclusion, quiet hours, duplicate suppression, and `<untrusted_content>` framing. Live MQTT broker adapter, bundled offline routing engine/map datasets, and ML prediction remain deferred. |

---

## OpenJarvis Framework Research Workstreams

OpenJarvis provides the underlying research engine for Tom. Framework development is organized into **five independent workstreams**:

Every item carries a maturity tag:

| Tag | Meaning | Contributor guidance |
|-----|---------|---------------------|
| **Ready** | Well-scoped, implementation path is clear | Pick it up — check [issues](https://github.com/open-jarvis/OpenJarvis/issues) for a spec or write one |
| **Design Needed** | Concept is clear but needs a spec before code | Start a [design discussion](https://github.com/open-jarvis/OpenJarvis/discussions) or draft an RFC |
| **Research-Stage** | Exploratory, needs investigation before designing | Read the relevant papers, prototype, share findings |

---

### Workstream 1: Continuous Operators & Agents

Operators are OpenJarvis's key differentiator — persistent, scheduled, stateful agents that run autonomously on personal devices. The current tick-based architecture (OperatorManager → TaskScheduler → AgentExecutor → OperativeAgent) is solid but needs hardening for truly long-horizon autonomy.

#### Where you can help

| Item | Maturity | Details |
|------|----------|---------|
| Operator health checks & heartbeat monitoring | **Ready** | Add liveness probes to OperatorManager; surface in `jarvis operators status`. Detect stalled operators beyond the existing reconciliation loop. |
| Metrics collection for operator manifests | **Ready** | The `metrics` field exists in `OperatorManifest` but is not collected. Wire it to telemetry. **Good first issue.** |
| Capability policy enforcement | **Ready** | `required_capabilities` field exists in manifests but is not enforced. Connect to the existing RBAC `CapabilityPolicy` system. **Good first issue.** |
| Rate limiting per operator | **Ready** | Prevent runaway operators from hammering inference. Add configurable rate limits to OperatorManager. |
| Operator composition / chaining | **Design Needed** | Express dependencies between operators (operator A feeds results to operator B). Requires design for data passing and scheduling semantics. |
| Event-driven operators | **Design Needed** | Operators that trigger on EventBus events (e.g., new file indexed, channel message received) rather than only cron/interval schedules. |
| Operator versioning & rollback | **Design Needed** | Run v2 of an operator alongside v1. Roll back automatically on repeated failures. |
| Self-improving operators via Learning | **Research-Stage** | Operators that use trace feedback to tune their own prompts, tool selection, and routing policies through the Learning primitive. |

---

### Workstream 2: Mobile & Messaging Clients

Personal AI must be accessible from the devices people actually carry. OpenJarvis runs on laptops, workstations, and servers — users interact via their phones.

**Currently supported:**

- **iMessage + SMS** via SendBlue — bidirectional, auto-detects iMessage vs SMS, thread replies, progress updates
- **Slack** via Socket Mode (slack-bolt) — bidirectional DMs, thread replies, Slack formatting, progress updates
- **Desktop/Browser** — Interact tab with real-time streaming, tool progress, telemetry footer

#### Where you can help

| Item | Maturity | Details |
|------|----------|---------|
| WhatsApp via Meta Cloud API | **Design Needed** | Baileys protocol is blocked by WhatsApp (405 errors). Need to implement via the official Meta WhatsApp Business API. Requires Meta Business account registration. |
| WhatsApp via Baileys (workaround) | **Blocked** | WhatsApp is actively blocking unofficial Baileys connections (405 Method Not Allowed). Monitor the [Baileys repo](https://github.com/WhiskeySockets/Baileys) for protocol updates. |
| Slack rich messages (Block Kit) | **Ready** | Current Slack responses use mrkdwn formatting. Add Block Kit support for structured responses with buttons, sections, and attachments. **Good first issue.** |
| Unified notification system | **Design Needed** | Push notifications when operators complete tasks or need user attention. Requires per-channel notification adapters. |
| Signal bidirectional | **Design Needed** | Currently send-only via signal-cli REST API. Add incoming message listener with background polling. |
| Voice interface | **Research-Stage** | Speech-to-text (Whisper) → agent → text-to-speech loop over phone channels. Existing `speech/` module provides a foundation. |
| Auto-restore channels on restart | **Ready** | Slack daemon and SendBlue auto-restore from saved bindings on server restart. Need to make this more robust for edge cases. |

---

### Workstream 3: Secure Cloud Collaboration

Personal AI's core tension: local models preserve privacy but lack capability; cloud models are powerful but require trusting a provider with your data. This workstream resolves that through **Minions-style collaborative inference** (local handles context, cloud handles reasoning) and **TEE-based confidential computing** (cloud cannot see your data even during inference).

**References:**

- [Minions: Cost-Efficient Local-Cloud LLM Collaboration](https://github.com/HazyResearch/minions)
- [TEE for Confidential AI Inference](https://openreview.net/forum?id=ey87M5iKcX) ([PDF](https://openreview.net/pdf?id=ey87M5iKcX))

#### Where you can help

| Item | Maturity | Details |
|------|----------|---------|
| Query complexity analyzer | **Ready** | Classify incoming queries by difficulty to decide local vs. cloud routing. Extends the existing `MultiEngine` routing logic. |
| Cost tracking per-query | **Ready** | `CloudEngine` already has pricing data. Surface per-query cost in traces and telemetry dashboards. **Good first issue.** |
| Redaction-before-cloud pipeline | **Ready** | Wire the existing `GuardrailsEngine` in REDACT mode as a mandatory pre-step before any cloud transmission. |
| Minion protocol (sequential) | **Design Needed** | Local model extracts and summarizes long context → cloud model reasons over the compressed result. Native reimplementation of the core [Minions](https://github.com/HazyResearch/minions) idea. |
| Minion protocol (parallel) | **Design Needed** | Local and cloud models work simultaneously on different aspects of a query; results are merged. Requires a new `HybridInferenceEngine` abstraction. |
| TEE attestation verification | **Design Needed** | Verify that cloud inference ran inside a trusted execution environment via cryptographic attestation. |
| Taint tracking across local/cloud boundary | **Design Needed** | The `TaintSet` already tracks PII/Secret labels. Add routing enforcement so tainted data only routes to attested TEE endpoints. |
| Speculative decoding (local draft + cloud verify) | **Research-Stage** | Local model generates candidate tokens; cloud model validates in parallel for latency reduction. |

---

### Workstream 4: Tutorials & Documentation

OpenJarvis has reference docs and four tutorials, but critical gaps remain in continuous agents, LM evaluation, learning approaches, and custom tools. Video tutorials are scoped as a contributor opportunity — written tutorials come first, with video scripts included so anyone can record.

#### Where you can help

| Item | Maturity | Details |
|------|----------|---------|
| "Building Continuous Agents" tutorial | **Ready** | Writing an operator TOML manifest, activating it, session persistence across ticks, daemon mode. Example: a research operator that monitors arxiv daily. |
| "Adding Custom Tools" tutorial | **Ready** | Implementing `BaseTool`, registering via `ToolRegistry`, wiring into agents. Example: a weather API tool. **Good first issue.** |
| "Testing & Comparing LMs" tutorial | **Ready** | Running benchmarks, comparing local vs. cloud models, interpreting telemetry (latency, cost, energy per token). Uses the existing `bench/` framework. |
| Per-platform installation guides | **Ready** | Expand `installation.md` with platform-specific walkthroughs: macOS + Ollama, Ubuntu + NVIDIA + vLLM, Windows + Ollama, Raspberry Pi. **Good first issue.** |
| "Learning & Model Selection" tutorial | **Design Needed** | Router policies (heuristic, learned, GRPO), proposed approaches like Thompson Sampling, trace-based reward signals. |
| Video tutorial infrastructure | **Design Needed** | Establish recording workflow, hosting (YouTube), MkDocs embedding. Write video scripts alongside written tutorials. |
| Interactive Jupyter notebook tutorials | **Design Needed** | Notebook versions of key tutorials for exploratory, cell-by-cell learning. |

---

### Workstream 5: Hardware Breadth

Personal AI means running on the hardware people actually own. Each new hardware target expands who can use OpenJarvis and generates data for the research agenda (energy, cost, latency tradeoffs across silicon).

Adding a new hardware target involves up to four components: hardware detection in `core/config.py`, an inference engine adapter in `engine/`, an energy monitor in `telemetry/`, and an entry in the GPU specs database in `telemetry/gpu_monitor.py`.

#### Where you can help

| Item | Maturity | Details |
|------|----------|---------|
| AMD Ryzen AI iGPU path | **Ready** | Strix Point RDNA 3.5 iGPU handles 7-8B via Vulkan. llama.cpp Vulkan backend works today. Needs hardware detection and energy monitor. **Good first issue.** |
| GPU specs database expansion | **Ready** | Add Intel Arc, Jetson Orin, Snapdragon specs to `GPU_SPECS` in `telemetry/gpu_monitor.py` (TFLOPS, bandwidth, TDP). **Good first issue.** |
| Intel Arc GPU (B580/B570) | **Design Needed** | 12GB VRAM, ~$250 consumer GPU. Viable for 7-8B models. Engine path: IPEX-LLM or llama.cpp SYCL backend. |
| NVIDIA Jetson Orin | **Design Needed** | Best-in-class edge device. Orin NX 16GB handles 7-8B models at 15-25 tok/s. Needs hardware detection, energy monitor (tegrastats), deployment guide. |
| Qualcomm Snapdragon X Elite NPU | **Design Needed** | 45 TOPS, Windows Arm laptops. ONNX Runtime + QNN Execution Provider is the viable path. |
| Intel Lunar Lake NPU via OpenVINO | **Design Needed** | 48 TOPS — most mature NPU software stack for x86 laptops. New engine wrapping OpenVINO GenAI. |
| Raspberry Pi 5 | **Design Needed** | CPU-only via llama.cpp ARM NEON for 1-3B models. $100 entry point for hobbyists. |
| Unified hardware benchmark suite | **Design Needed** | Standardized benchmark that runs the same workloads across all supported hardware, producing comparable energy/latency/throughput/cost numbers. |
