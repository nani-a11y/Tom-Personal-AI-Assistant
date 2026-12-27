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
- `timeout` / `cancelled`
- `malformed_result` / `capability_failure`

Raw tracebacks, secrets, and `/home/...` or `/Users/...` paths are sanitized before returning `UnifiedResponse`.

---

## 4. Security & Privacy Boundaries

- **Strict bool authorization:** `authorization_granted is True` checked both during routing and again at the execution gate. Non-bool truthy values (e.g. `"true"`) fail closed.
- **No fallback bypass:** Abstained or denied sensitive decisions never fall back to execution (`capability_id=None`).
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
