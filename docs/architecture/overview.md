---
title: Architecture Overview
description: The five-primitive architecture behind OpenJarvis — Intelligence, Engine, Agents, Tools, and Learning
search:
  boost: 2
---

# Architecture Overview

OpenJarvis is a research framework for studying on-device AI systems. Its architecture is organized around **five core abstractions** -- Intelligence, Engine, Agentic Logic, Memory, and Learning -- that work together through trace-driven feedback.

![OpenJarvis Architecture](../assets/OpenJarvis_Architecture.png)

---

## Tom: Central Intelligence System Architecture

**Tom** is designed as a single, unified, local-first central intelligence system built on top of the OpenJarvis foundations. While OpenJarvis provides modular research primitives, Tom acts as the autonomous personal assistant that orchestrates these primitives into a continuous, cohesive, and secure user experience.

```mermaid
flowchart TD
    User["User ('Boss')"]
    UI["User Interface & Integrations<br/>(Voice Chat, CLI, Desktop GUI, Web)"]

    subgraph CentralIntelligence["Tom: Central Intelligence System"]
        Core["Tom Core<br/>(Central Reasoning, Intent & Multi-Step Decision-Making)"]
        Voice["Voice Engine<br/>('Hey Tom' Wake Word, Faster-Whisper STT, Kokoro TTS, 'Tom, stop' Interrupt)"]
        ModelOrch["AI Model Orchestration<br/>(Local Ollama qwen2.5:3b & Authorized Task Routing)"]
        Memory["Long-Term Memory<br/>(Conversations, Preferences, Decisions, Projects, SQLite/FTS5)"]
        Situational["Situational Awareness<br/>(Temporal Context, System Health, Tasks, Project Continuity)"]
        Automation["Local Automation Engine<br/>(Background Reminders, Task Execution, Safe Files, Terminal Allowlist)"]
        Security["Security & Permission Management<br/>(Local-First Boundary, 3-Tier Permission Gate, Safe Credentials)"]
        AgentOrch["Agent Orchestration<br/>(Cybersecurity, Programming, Research, Planning, Sysadmin)"]
        ToolsDevices["Tool & Device Integrations<br/>(Filesystem, Terminal, Scheduler, Vision, Desktop Control, Smart Home)"]
    end

    User <--> UI
    UI <--> Voice
    UI <--> Core
    Voice <--> Core
    Core <--> ModelOrch
    Core <--> Memory
    Core <--> Situational
    Core <--> Automation
    Automation <--> Security
    Core <--> Security
    Security <--> ToolsDevices
    Core <--> AgentOrch
    AgentOrch <--> ToolsDevices
```

### The 10 Architectural Subsystems

1. **Tom Core (Central Reasoning & Decision-Making)**:
   - Evaluates incoming voice, text, and multimodal requests.
   - Interprets user intentions, breaks goals into multi-step execution plans, and maintains persona consistency (addressing the user as "boss", communicating with natural, honest, and professional judgment).
   - Manages situational awareness (current time, date, context, system health, and task status).

2. **AI Model Orchestration**:
   - Manages inference engine selection dynamically based on query type, task complexity, and hardware limits.
   - Defaults to local execution via Ollama (configured with `qwen2.5:3b` at 2048 context to protect the 8 GB RAM laptop envelope).
   - Routes to authorized secondary models only when explicitly configured by the user.

3. **Voice Engine**:
   - Provides fully offline, continuous voice interaction.
   - Includes local wake-word detection (**"Hey Tom"**) and speech recognition (Faster-Whisper `base` CPU int8).
   - Speech synthesis via Kokoro TTS (`bm_george` British English voice at 24 kHz).
   - Manages continuous conversation states (`WAKE_LISTEN` → `USER_LISTEN` → `TRANSCRIBE` → `THINK` → `EXECUTE` → `SPEAK` → `WAKE_LISTEN`).
   - Asynchronous audio monitoring for the **"Tom, stop"** interrupt command to cancel playback and LLM stream immediately.

4. **Long-Term Memory & Context Continuity**:
   - Maintains durable continuity across sessions and system reboots via `openjarvis.memory.tom_memory`.
   - Backed by zero-dependency local SQLite with FTS5 BM25 full-text indexing and sync triggers.
   - Organized into **four core memory pillars**:
     - *User Profile*: Preferences, communication style, tools, stable facts (`CATEGORY_USER_PROFILE`).
     - *Project Memory*: Objectives, tech stack, progress, key architecture decisions, blockers (`CATEGORY_PROJECT`).
     - *Episodic Memory*: Past conversations, lessons learned, troubleshooting episodes (`CATEGORY_EPISODIC`).
     - *Active Context*: Current tasks, recent goals, ephemeral notes (`CATEGORY_ACTIVE_CONTEXT`).
   - **Sensitive Credential Protection**: Automated filter rejecting API keys, passwords, bearer tokens, private keys, and DB connection strings with `SensitiveMemoryError`.
   - **Upsert & Deduplication**: Prevents duplicate memory entries by upserting on key or identical content.
   - **Dynamic Context Injection**: Sanitized FTS5 queries inject top-3 relevant facts formatted within a compact token ceiling (<350 tokens) to preserve the 2,048-token context ceiling.
   - **Voice & CLI Management**: Full parity across hands-free voice loop (`"Tom, remember that..."`), chat REPL (`/remember`, `/memory`), and dedicated CLI subcommands (`jarvis memory remember`, `list`, `search`, `update`, `delete`, `clear`, `stats`).

5. **Situational Awareness & Temporal Context**:
   - Real-time environmental and temporal intelligence via `openjarvis.situational`.
   - **Temporal Reasoning**: Local timezone-aware system clock queries (`DateTimeInfo`), day-of-week tracking, relative date resolution (today, tomorrow, yesterday, next week), and deadline countdowns.
   - **System Health Monitoring**: Safe, read-only hardware introspection (`SystemHealth`) reporting OS release, CPU utilization %, RAM GB and %, Disk free space/%, battery percentage/status, and network connectivity.
   - **Sanitized Process Inspection**: Read-only listing of top resource consumers strictly hiding CLI arguments and environment variables to prevent credential or token exposure.
   - **Task & Deadline Awareness**: Direct integration with `SchedulerStore` (`~/.openjarvis/scheduler.db`) without redundant storage, tracking priority (high/medium/low), deadlines, and overdue states.
   - **Project Continuity**: Direct integration with `TomMemory` (`category="project"`) answering "Where did we stop with Tom?" and tracking active objectives, blockers, and next steps.
   - **Compact Briefing Injection**: Automatically injects a consolidated briefing (<150 tokens) into generation history, ensuring full awareness without exceeding context limits.
   - **Deterministic Fast Path**: Deterministic zero-latency answers for direct factual queries ("what time is it?", "where did we stop with tom?", "how is the system doing?", "what's scheduled for tomorrow?").
   - **Interface Parity**: Unified across continuous hands-free voice loop, push-to-talk, and CLI chat REPL with dedicated slash commands (`/time`, `/system`, `/task`, `/status`).

6. **Task Execution & Local Automation**:
   - Autonomous local execution subsystem via `openjarvis.automation`.
   - **Background Reminders (`TomReminderService`)**: Persistent one-time, interval, and recurring daily/weekly schedules backed by SQLite `SchedulerStore`. Reliable delivery via desktop `notify-send` and in-process listeners. Atomic duplicate prevention and automatic recovery of missed reminders after downtime.
   - **Task Lifecycle & Execution (`TomTaskExecutor`)**: Full CRUD support (create, list, update, complete, cancel, execute). Tracks run timestamps, duration, success/failure status, and execution notes in SQLite `task_run_logs` while preserving priority (`high`, `medium`, `low`) and deadlines.
   - **Safe File Operations (`SafeFileOperations`)**: Controlled filesystem operations (`list`, `read`, `mkdir`, `write`, `move`, `delete`). Restricts access to permitted directories, blocks directory traversal (`..`), denies sensitive files (`.env`, `credentials`, `id_rsa`), and prevents silent overwrites.
   - **Controlled Terminal Execution (`CommandExecutor`)**: Strict allowlist of safe development and system binaries (`ls`, `cat`, `grep`, `git`, `python3`, `npm`, etc.). Rejects dangerous patterns (`sudo`, `su`, fork bombs, piping to `sh`, root modification). Bounded timeouts and output size limits.
   - **Three-Tier Permission Gate (`PermissionManager`)**:
     - *`READ_ONLY`*: Safe inspection, executes automatically.
     - *`REVERSIBLE`*: Safe state changes with audit logging.
     - *`DESTRUCTIVE`*: File deletions, overwrites, or destructive commands strictly requiring explicit user confirmation before proceeding.
   - **Ambiguity Detection & Parity (`AutomationIntentParser`)**: Detects ambiguous commands ("delete that file", "remind me later", "fix it") and asks targeted clarification questions. Full parity across CLI chat REPL (`/remind`, `/file`, `/exec`, enhanced `/task`) and hands-free voice state machine.

7. **Agent Orchestration (`openjarvis.orchestration`)**:
   - Central Tom Core coordinates specialized domain subagents with strict resource discipline:
     - *`TomResearchAgent`*: Information gathering, document ingestion, verified evidence extraction, and synthesis using read-only tools.
     - *`TomCodingAgent`*: Source code analysis, syntax checking, bug troubleshooting, patch suggestions, and test execution confined to `~/.openjarvis/workspace`.
     - *`TomSystemAgent`*: Deep hardware diagnostics, load triage, and sanitized process inspection.
   - **Deterministic Core Services**: Memory, tasks, reminders, and security remain deterministic Python services (`TomMemory`, `TomTaskExecutor`, `PermissionManager`), eliminating LLM hallucinations, token bloat, and prompt-injection security bypasses.
   - **8 GB RAM Hardware Envelope**: Sequential subagent execution reusing the running `qwen2.5:3b` Ollama engine instance with strict 2,048-token context limits (`num_ctx=2048`) and zero concurrent model loading.
   - **Security Quarantine**: Subagent outputs are encapsulated in `<untrusted_content>` tags, neutralising prompt injection delimiters before Tom Core synthesis.
   - **Voice & CLI Parity**: Intermediate verbal acknowledgments ("Looking into that for you, boss..."), continuous "Tom, stop" interruption monitoring, and `/agents` CLI status inspection.

8. **Tool and Device Integrations**:
   - Central interface to local operating system resources and external hardware.
   - Local tools: file management, safe terminal execution, task scheduling (`TaskScheduler`).
   - Multimodal inputs: computer vision (screenshots, image analysis, webcam feeds).
   - Desktop automation: computer control (clicks, typing, application management).
   - Smart environment: local smart-home integrations (Home Assistant, MQTT).
   - Personal navigation: offline routing, location-aware travel planning.

9. **Security and Permission Management**:
   - Enforces the strict local-first operating boundary with zero unauthorized cloud transmissions.
   - **Three-Tier Permission Gate**: Strict categorization (`READ_ONLY`, `REVERSIBLE`, `DESTRUCTIVE`) with SHA-256 action fingerprinting and mandatory human-in-the-loop authorization for destructive operations.
   - **Narrow Permitted Roots**: Disallows ambient default expansion to `$HOME` or system root when launched from user home directories.
   - **Filesystem TOCTOU Protection**: Enforces descriptor-relative operations (`os.open` with `dir_fd` and `O_DIRECTORY | O_NOFOLLOW`) preventing intermediate symlink swap race conditions.
   - **Git Tool Hardening**: Neutralizes external `textconv` filters and helper pagers via `-c diff.textconv=false`, `-c core.attributesFile=/dev/null`, and `--no-textconv`.
   - **Prompt Injection & Untrusted Content Containment**: Encapsulates external web, file, tool, and terminal content in `<untrusted_content>` tags with strict instruction override prevention. Permission decisions reside strictly in trusted Python code.
   - **Unified Credential Sanitization**: Prevents passwords, API keys (Anthropic, OpenAI, AWS, GitHub, Stripe), JWT tokens, and private keys from being stored in `TomMemory` or leaked in logs.
   - **Voice Safety**: Rejects ambiguous, hesitant, or conflicting spoken confirmations before checking affirmative keywords.

10. **User Interface and Platform Integrations**:
   - Unified interface layer serving CLI voice/text chat (`run_tom.sh`, `python -m openjarvis.cli chat --voice`), desktop GUI (Tauri), and background daemons.
   - Ensures conversational continuity regardless of whether accessed via terminal or graphical interface.

---

## Primitive Descriptions

### Intelligence

The Intelligence primitive handles **model definition and catalog**. It maintains a catalog of known models (`BUILTIN_MODELS`) with metadata such as parameter count, context length, VRAM requirements, and supported engines. The `IntelligenceConfig` captures the full identity of the configured model — its weight path, quantization format, preferred engine, fallback chain, and generation defaults (`temperature`, `max_tokens`, `top_p`, `top_k`, `repetition_penalty`, `stop_sequences`).

Models discovered at runtime from running engines are automatically merged into the `ModelRegistry`, so the system always has an up-to-date view of what is available. Query routing has moved to the Learning primitive — see the [Learning & Traces](learning.md) documentation.

### Engine

The Engine primitive provides the **inference runtime** — the layer that actually runs language models. All backends implement the `InferenceEngine` ABC with a uniform interface: `generate()`, `stream()`, `list_models()`, and `health()`. Supported backends include Ollama, vLLM, SGLang, llama.cpp, and Cloud (OpenAI, Anthropic, Google).

Each engine is configured via its own sub-section in `config.toml` (e.g., `[engine.ollama]`, `[engine.vllm]`, `[engine.llamacpp]`). Engine discovery probes all registered backends for health, returning healthy engines sorted with the user's configured default first. The system automatically falls back to any available engine if the preferred one is unavailable.

### Agentic Logic

The Agentic Logic primitive implements **pluggable agents** that handle queries with varying levels of sophistication. The agent hierarchy is organized around `BaseAgent` (ABC with concrete helpers) and `ToolUsingAgent` (intermediate base for agents that accept tools, with `accepts_tools = True`). Nine agent types are available: `SimpleAgent` (single-turn, no tools), `OrchestratorAgent` (multi-turn tool-calling loop with function_calling and structured modes), `NativeReActAgent` (Thought-Action-Observation loop), `NativeOpenHandsAgent` (CodeAct-style code execution), `RLMAgent` (recursive LM with persistent REPL), `OpenHandsAgent` (wraps real `openhands-sdk`), `ClaudeCodeAgent` (Claude Agent SDK via Node.js subprocess), `OperativeAgent` (persistent scheduled agent with state management), and `MonitorOperativeAgent` (long-horizon agent with configurable strategy axes).

The sandbox module (`openjarvis.sandbox`) adds a `SandboxedAgent` wrapper that runs any `BaseAgent` inside a Docker or Podman container with mount-security enforcement, and a `ContainerRunner` that manages the container lifecycle.

Agent behavior is configured through `[agent]` in `config.toml`, including the default agent, turn limits, tool list, optional system prompt, and the `context_from_memory` flag (previously `context_injection`) that controls automatic memory context injection. Sandbox configuration lives in `[sandbox]`. All agents implement the `BaseAgent` ABC with a `run()` method, and are registered via `@AgentRegistry.register("name")`.

### Memory

The Memory primitive provides **persistent, searchable storage** for documents and knowledge. Five backends are available: SQLite/FTS5 (zero-dependency default), FAISS (dense vector retrieval), ColBERTv2 (late interaction), BM25 (classic term-frequency), and Hybrid (Reciprocal Rank Fusion of sparse + dense). Storage backends are configured under `[tools.storage]` in `config.toml` (the `[memory]` section is still accepted as a backward-compatible alias).

The memory pipeline includes document ingestion, chunking, embedding generation, and context injection. When a user sends a query and `agent.context_from_memory` is enabled, relevant documents are retrieved and prepended to the prompt with source attribution.

### Learning & Traces

The Learning system is the fifth primitive, connecting the other four through **trace-driven feedback**. Every agent interaction can produce a `Trace` capturing the full sequence of steps — routing decisions, memory retrieval, inference calls, tool invocations, and final responses. The `TraceAnalyzer` computes statistics from accumulated traces, and the `TraceDrivenPolicy` uses these statistics to learn which model/agent/tool combinations produce the best outcomes for different query types.

The learning system is configured through nested sub-sections in `config.toml`: `[learning.routing]` controls the router policy (heuristic, learned, sft, grpo), `[learning.intelligence]` controls the model-level learning policy, `[learning.agent]` controls agent advisor and ICL updater policies, and `[learning.metrics]` sets the composite reward function weights. The pillar also includes LLM-guided spec search, a frontier-driven loop that improves the local harness — see [Learning architecture: LLM-guided spec search](learning.md#llm-guided-spec-search-frontier-driven-harness-learning).

---

## The Registry Pattern

All extensible components in OpenJarvis use a **decorator-based registry** for runtime discovery. The pattern is implemented in `RegistryBase[T]`, a generic base class that provides isolated storage per typed subclass.

```python
from openjarvis.core.registry import EngineRegistry

@EngineRegistry.register("ollama")
class OllamaEngine(InferenceEngine):
    ...
```

Each registry provides:

| Method | Description |
|--------|-------------|
| `register(key)` | Decorator that registers a class under a key |
| `register_value(key, value)` | Imperative registration |
| `get(key)` | Retrieve by key (raises `KeyError` if missing) |
| `create(key, *args, **kwargs)` | Look up and instantiate |
| `items()` | All `(key, entry)` pairs |
| `keys()` | All registered keys |
| `contains(key)` | Check if key exists |
| `clear()` | Remove all entries (for tests) |

**Typed registries** in the system:

| Registry | Type Parameter | Purpose |
|----------|---------------|---------|
| `ModelRegistry` | `Any` (ModelSpec) | Model metadata |
| `EngineRegistry` | `Type[InferenceEngine]` | Inference backends |
| `MemoryRegistry` | `Type[MemoryBackend]` | Memory backends |
| `AgentRegistry` | `Type[BaseAgent]` | Agent implementations |
| `ToolRegistry` | `Any` (BaseTool classes) | Tool implementations |
| `RouterPolicyRegistry` | `Any` (RouterPolicy classes) | Router policies |
| `BenchmarkRegistry` | `Any` (BaseBenchmark classes) | Benchmark implementations |
| `ChannelRegistry` | `Any` (BaseChannel classes) | Channel implementations |

!!! info "Adding a new component"
    To add a new backend, implement the appropriate ABC and decorate it with
    the corresponding registry decorator. No factory modifications are needed --
    the component becomes automatically discoverable at runtime.

---

## Source Directory Layout

```
src/openjarvis/
    core/               Core infrastructure shared by all primitives
        registry.py         RegistryBase[T] and typed subclass registries
        types.py            Message, ModelSpec, Trace, TelemetryRecord, etc.
        config.py           JarvisConfig, hardware detection, TOML loading
        events.py           EventBus pub/sub system (EventType, Event)

    intelligence/       Intelligence primitive -- model definition & catalog
        model_catalog.py    BUILTIN_MODELS list, merge_discovered_models()
        _stubs.py           (backward-compat shim -- re-exports from learning._stubs)
        router.py           (backward-compat shim -- re-exports from learning.router)

    engine/             Engine primitive -- inference runtime backends
        _stubs.py           InferenceEngine ABC
        _base.py            EngineConnectionError, messages_to_dicts()
        _openai_compat.py   Shared base for OpenAI-compatible engines
        _discovery.py       discover_engines(), discover_models(), get_engine()
        ollama.py           Ollama backend (native HTTP API)
        openai_compat_engines.py  Data-driven registration (vLLM, SGLang, llama.cpp, MLX, LM Studio)
        cloud.py            Cloud backend (OpenAI, Anthropic, Google SDKs)

    agents/             Agentic Logic primitive -- pluggable agents
        _stubs.py           BaseAgent ABC, ToolUsingAgent, AgentContext, AgentResult
        simple.py           SimpleAgent (single-turn, no tools)
        orchestrator.py     OrchestratorAgent (multi-turn tool loop, function_calling + structured)
        native_react.py     NativeReActAgent (Thought-Action-Observation loop)
        native_openhands.py NativeOpenHandsAgent (CodeAct-style code execution)
        rlm.py              RLMAgent (recursive LM with persistent REPL)
        openhands.py        OpenHandsAgent (wraps real openhands-sdk)
        react.py            Backward-compat shim (re-exports NativeReActAgent as ReActAgent)
        claude_code.py      ClaudeCodeAgent (Claude Agent SDK via Node.js subprocess)
        claude_code_runner/ Bundled Node.js runner for the Claude Agent SDK

    sandbox/            Container sandbox for isolated agent execution
        runner.py           ContainerRunner (Docker/Podman lifecycle), SandboxedAgent wrapper
        mount_security.py   MountAllowlist, validate_mounts() (path security)

    memory/             Memory primitive -- persistent searchable storage
        _stubs.py           MemoryBackend ABC, RetrievalResult
        sqlite.py           SQLite/FTS5 backend (zero-dependency default)
        faiss_backend.py    FAISS dense retrieval backend
        colbert_backend.py  ColBERTv2 late interaction backend
        bm25.py             BM25 (Okapi) term-frequency backend
        hybrid.py           Hybrid RRF fusion backend
        chunking.py         ChunkConfig, Chunk, chunk_text()
        ingest.py           Document ingestion (file reading, directory walking)
        context.py          Context injection (inject_context, source attribution)
        embeddings.py       Embedder ABC, SentenceTransformerEmbedder

    learning/           Learning system -- router policies & rewards
        _stubs.py           RouterPolicy ABC, QueryAnalyzer ABC, RewardFunction ABC, RoutingContext
        router.py           HeuristicRouter, DefaultQueryAnalyzer, build_routing_context()
        heuristic_policy.py Wires HeuristicRouter into RouterPolicyRegistry
        trace_policy.py     TraceDrivenPolicy (learns from trace outcomes)
        grpo_policy.py      GRPORouterPolicy (stub for future RL)
        heuristic_reward.py HeuristicRewardFunction (latency/cost/efficiency)

    traces/             Trace system -- interaction recording
        store.py            TraceStore (SQLite persistence)
        collector.py        TraceCollector (wraps agents, records traces)
        analyzer.py         TraceAnalyzer (aggregated statistics)

    tools/              Tool system -- pluggable tool implementations
        _stubs.py           BaseTool ABC, ToolSpec, ToolExecutor
        calculator.py       CalculatorTool (ast-based safe eval)
        think.py            ThinkTool (reasoning scratchpad)
        retrieval.py        RetrievalTool (memory search)
        llm.py              LLMTool (sub-model calls)
        file_read.py        FileReadTool (safe file reading)

    telemetry/          Telemetry -- inference metrics recording
        store.py            TelemetryStore (SQLite, EventBus subscription)
        aggregator.py       TelemetryAggregator (per-model/engine stats)
        wrapper.py          instrumented_generate() wrapper

    server/             API server -- OpenAI-compatible HTTP API
        app.py              FastAPI application factory
        routes.py           /v1/chat/completions, /v1/models, /health

    bench/              Benchmarking framework
        _stubs.py           BaseBenchmark ABC, BenchmarkSuite
        latency.py          LatencyBenchmark (per-call latency)
        throughput.py       ThroughputBenchmark (tokens/second)

    security/           Security guardrails
        _stubs.py           BaseScanner ABC
        types.py            ThreatLevel, RedactionMode, ScanFinding, ScanResult
        scanner.py          SecretScanner, PIIScanner
        guardrails.py       GuardrailsEngine (wraps InferenceEngine)
        file_policy.py      is_sensitive_file(), DEFAULT_SENSITIVE_PATTERNS
        audit.py            AuditLogger (SQLite security events)

    channels/           Channel messaging
        _stubs.py           BaseChannel ABC, ChannelMessage, ChannelStatus
        whatsapp_baileys.py WhatsAppBaileysChannel (Baileys protocol via Node.js bridge)
        whatsapp_baileys_bridge/ Bundled Node.js Baileys bridge

    scheduler/          Task scheduling system
        scheduler.py        TaskScheduler (cron/interval/once, background polling)
        store.py            SchedulerStore (SQLite persistence + run logs)
        tools.py            MCP scheduler tools (schedule_task, list, pause, resume, cancel)

    cli/                CLI commands (Click-based)
        ask.py              jarvis ask -- query the assistant
        serve.py            jarvis serve -- start API server

    sdk.py              Jarvis class -- high-level Python SDK
    mcp/                MCP (Model Context Protocol) layer
```

---

## How the Primitives Interact

### EventBus: The Connective Tissue

All primitives communicate through a **thread-safe pub/sub EventBus** defined in `core/events.py`. The bus uses synchronous dispatch -- subscribers are called in registration order within the publishing thread.

**Event types** in the system:

| Event | Publisher | Purpose |
|-------|----------|---------|
| `INFERENCE_START` / `INFERENCE_END` | Engine / Agent | Track inference calls |
| `TOOL_CALL_START` / `TOOL_CALL_END` | ToolExecutor | Track tool usage |
| `MEMORY_STORE` / `MEMORY_RETRIEVE` | Memory backends | Track memory operations |
| `AGENT_TURN_START` / `AGENT_TURN_END` | Agents | Track agent lifecycle |
| `TELEMETRY_RECORD` | TelemetryStore | Publish telemetry records |
| `TRACE_STEP` / `TRACE_COMPLETE` | TraceCollector | Trace lifecycle events |
| `CHANNEL_MESSAGE_RECEIVED` / `CHANNEL_MESSAGE_SENT` | WhatsAppBaileysChannel | Track channel messaging |
| `SECURITY_SCAN` / `SECURITY_ALERT` / `SECURITY_BLOCK` | GuardrailsEngine | Track security scanning |
| `scheduler_task_start` / `scheduler_task_end` | TaskScheduler | Track scheduled task execution |

### Dependency Flow

The primitives form a directed dependency graph:

1. **Agentic Logic** depends on Engine (for inference) and Memory (for context)
2. **Intelligence** provides model selection to agents via Learning policies
3. **Learning** reads from Traces, which are produced by Agentic Logic
4. **Memory** is independent but consumed by agents and tools
5. **Engine** is independent but consumed by agents and the SDK

This creates a feedback loop: agents produce traces, traces inform learning, learning improves routing, and better routing improves agent performance.
