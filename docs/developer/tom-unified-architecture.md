# Phase 4 — Tom Unified Integration & Assurance

## 1. Architecture Overview

**Tom Unified Integration & Assurance** (`src/openjarvis/orchestration/unified_pipeline.py`, `src/openjarvis/cli/unified_cmd.py`) connects Tom's three native Phase 1–3 foundations through one consistent, secure, CPU-friendly **10-step request lifecycle**.

```mermaid
flowchart LR
    U["User Input (text or voice)"] --> N["1-2. Validate, Normalize & Sanitize"]
    N --> R["3. TomIntentRouter (non-executing)"]
    R -->|abstained| A["Outcome: UNKNOWN / AMBIGUOUS / PERMISSION_REQUIRED / UNAVAILABLE"]
    R -->|recommended| G["4. Live UnifiedCapabilityRegistry"]
    G --> AV["5. Availability & Execution-Disabled Check"]
    AV --> P["6. Permission & Policy Gate (strict bool)"]
    P --> V["7. Capability Input Validation"]
    V --> E["8. Approved Handler (timeout / cancel)"]
    E --> O["9-10. Result Validation & Sanitized UnifiedResponse"]
```

---

## 2. Integration Map (Before → After Phase 4)

| Foundation | Pre-Phase 4 Status | Phase 4 Integration |
| :--- | :--- | :--- |
| **Tom Voice Intelligence** (`speech/duplex_session.py`) | Standalone controller & CLI | Connected via `modality="voice"` normalization + `tom.voice.session` read-only status handler (zero hidden mic activation) |
| **Tom Intent Intelligence** (`orchestration/intent_intelligence.py`) | Standalone non-executing router | First-stage router inside `TomUnifiedPipeline`, backed by live `UnifiedCapabilityRegistry` (detects stale registrations) |
| **Tom Cybersecurity Intelligence** (`security/cyber_intelligence.py`) | Standalone analyzer & CLI | Connected via `tom.security.analysis` (defensive education + untrusted SARIF/JSON analysis) and `tom.security.authorized_test` (strictly `EXECUTION_DISABLED`) |
| **Core Orchestrator / Ollama / Tasks / Notes** | Existing modules | Left unchanged; handlers attach cleanly to `UnifiedCapabilityRegistry` without creating a second agent framework |
| **MCP 9-tool server & Agensi v1.0** | Protected deliverables | Completely untouched |

---

## 3. Consistent Outcome & Error Semantics

`ExecutionOutcome` standardizes every termination state:
- `success`
- `unknown_intent` / `ambiguous_intent`
- `capability_unavailable` / `stale_registration` / `backend_unavailable`
- `permission_required` / `permission_denied`
- `execution_disabled`
- `invalid_input`
- `capacity_exhausted`
- `timeout` / `cancelled`
- `malformed_result` / `sanitization_failure` / `capability_failure`

Raw tracebacks, secrets, and `/home/...` or `/Users/...` paths are sanitized before returning `UnifiedResponse`.

---

## 4. Security & Privacy Boundaries

- **Strict bool authorization & state reconciliation:** `authorization_granted is True` is checked both during routing and again at the execution gate. Non-bool truthy values (e.g. `"true"`) fail closed. Intent-level `requires_authorization` only yields `permission_required` when authorization is absent (`not auth_ok`) and the intent is neither `unknown` nor ambiguous (`needs_clarification=True`). `authorization_granted=True` never bypasses unknown/ambiguous abstentions, capability-level policy checks (`permission_denied`), or independent `execution_disabled` guards.
- **No fallback bypass:** Abstained or denied sensitive decisions never fall back to execution (`capability_id=None`).
- **Dynamic registry/router synchronization:** `UnifiedCapabilityRegistry` maintains a monotonic `version` counter incremented on `register_handler()` and `remove()`. The default `TomIntentRouter` refreshes automatically when the version changes, while explicitly injected custom routers retain their original routing policy.
- **Untrusted `evidence_framed` reconstruction:** Field names never bypass sanitization. Caller-supplied `evidence_framed` strings are always sanitized (`BoundaryGuard` → `CredentialStripper` → path masking → `sanitize_untrusted_content`) and re-wrapped in a single valid `<untrusted_content>` frame.
- **Dictionary key sanitization & fail-closed outcomes:** Dictionary keys must be scalar primitives (`str`, `int`, `float`, `bool`) and are sanitized alongside values. Key collisions after sanitization or sanitizer exceptions fail closed with `sanitization_failure`, `data={}`, `sanitized=False`, and a generic public error message.
- **Bounded concurrency & cancellation semantics:** Handler execution uses a non-blocking `threading.BoundedSemaphore(max_workers)` (`DEFAULT_MAX_CONCURRENT_WORKERS = 4`) returning `capacity_exhausted` when full. Permits are released **only** inside the worker's `finally` block after the thread exits, preventing unbounded thread growth when handlers outlive request timeouts. Python cannot forcibly kill a running thread safely; cooperative pre-flight cancellation/deadline checks prevent unstarted handlers from running, and active/consequential security-testing backends remain strictly `EXECUTION_DISABLED`. After polling exits, cancellation is re-checked ahead of deadline expiry (`CANCELLED` → `TIMEOUT` → result) so late completions never yield false `success`.
- **Voice transcripts:** Treated as untrusted input, sanitized and framed via `BoundaryGuard(mode="redact", enabled=True, require_scanners=True)` + `CredentialStripper` + path masking + `sanitize_untrusted_content`.
- **Cybersecurity reports:** Remain untrusted, bounded (`2 MiB`, `500` findings), redacted before truncation, and framed in `<untrusted_content>`. Active testing stays `EXECUTION_DISABLED`.
- **Local-only:** Default registry marks all wired capabilities `local_only=True` with zero cloud fallback.

---

## 5. CLI Usage

```bash
# Inspect live unified capability registry
jarvis unified status
jarvis unified status --json

# Trace a text or voice request through the 10-step lifecycle
jarvis unified run "Explain SSRF hardening"
jarvis unified run "Run a penetration test" --json
```

---

## 6. Measured Performance (Actual Laptop)

Measured on **Dell Latitude 3400** (`Intel Core i5-8265U`, 8 cores, `7.6 GiB RAM`, `Intel UHD 620`, Parrot Security 7.5, Python `3.13.5`) across `n = 200` synthetic 10-step unified lifecycle requests:
- **Median (p50) latency:** `0.60 ms`
- **p95 latency:** `0.97 ms`
- **Peak traced Python memory:** `622.2 KiB` (`current: 350.1 KiB`)
- **Dependencies added:** `0` | **Models downloaded:** `0`

---

## 7. Deferred Decisions & Limitations

- Live Ollama/Faster-Whisper/Kokoro handlers are **planned**, not auto-wired into `build_default_registry()` yet (keeps startup lightweight and zero-download).
- External active security testing backends (Strix, PentestAgent, Decepticon) remain unapproved and disabled.
- PR #37 deferred audit items remain separate and unbundled.
