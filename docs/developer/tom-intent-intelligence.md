# Phase 2 — Tom Intent Intelligence

## 1. Overview

**Tom Intent Intelligence** (`src/openjarvis/orchestration/intent_intelligence.py`, `src/openjarvis/cli/intent_cmd.py`) is Tom's lightweight, native, non-executing first-stage intent classifier and capability recommender.

It implements the routing boundary:

```text
Request → Tom Intent Intelligence → Capability Registry → Permission / Security Validation → Execution → Result
```

- **Zero model weights, zero downloads, zero new dependencies, zero network calls.**
- **Strict separation of routing vs. execution:** `TomIntentRouter.route()` only returns an immutable `IntentDecision` recommendation; it never invokes LLMs, tools, files, shell commands, or specialist agents.
- **Native implementation:** Tom does **not** install, import, bundle, or call Laya or any Laya model checkpoint.

---

## 2. Upstream Research Reference (Apache-2.0 Attribution)

- **Reference studied:** `https://github.com/NandhaKishorM/laya` @ `e61e9238bb45e4b75543104b429bff61e9ef8170` (Apache License 2.0).
- **Clean-room attribution:** No source code, model weights, or bundled assets were copied.

| Upstream Idea | Status in Tom | Rationale |
| :--- | :--- | :--- |
| Fast first-stage routing before LLM | **Adopted** | Deterministic rule pass runs in ~132 µs on CPU-only i5-8265U |
| Typed decision outputs | **Adopted** | Immutable `IntentDecision`, `IntentCandidate`, `ScriptSignal` dataclasses |
| Language/script-aware routing | **Adapted** | Reuses `detect_script_language` from `openjarvis.speech.duplex_session`; honestly marks pure Latin text as `unknown` |
| Confidence-aware decisions | **Adapted** | Explicit `heuristic_rule_score` label — never misrepresented as calibrated probabilities |
| Abstention on ambiguity/insufficient evidence | **Adopted** | Abstains on ties/narrow margins, unknown intent, unavailable capabilities, or unresolved authorization |
| Explicit fallback paths | **Adopted** | Recommends `tom.conversation.local` only when safe/appropriate (never bypasses authz) |
| Separation of routing vs. execution | **Adopted** | `route()` is pure read-only classification |
| ModernBERT-large (421M) / mmBERT-base (322M) checkpoints | **Rejected** | Exceeds lightweight zero-download CPU-only constraints for Phase 2 |
| HTTP server (`laya-serve`) / cloud adapters | **Rejected** | Unnecessary runtime overhead and external surface |

---

## 3. Supported Intent Categories & Capability Catalog

| Category | Capability ID | Default Status | Requires Authz |
| :--- | :--- | :---: | :---: |
| `general_conversation` | `tom.conversation.local` | Available | No |
| `research_retrieval` | `tom.research.local` | Available | No |
| `image_generation` | `tom.image.generation` | **Unavailable** | No |
| `voice_speech` | `tom.voice.session` | Available | Yes |
| `cybersecurity_analysis` | `tom.security.analysis` | Available | No |
| `authorized_security_testing` | `tom.security.authorized_test` | Available | Yes |
| `memory_retrieval` | `tom.memory.search` | Available | No |
| `productivity_tasks` | `tom.productivity.tasks` | Available | No |
| `file_document_analysis` | `tom.files.analysis` | Available | Yes |
| `desktop_control` | `tom.desktop.control` | Available | Yes |
| `smart_environment` | `tom.environment.control` | Available | Yes |
| `navigation` | `tom.navigation.offline` | Available | Yes |

Unavailable or unregistered capabilities always return `abstained=True`, `capability_id=None`, `safe_to_execute=False`.

---

## 4. Decision Schema & Abstention Semantics

Every call to `TomIntentRouter.route(request_text, authorization_granted=False)` returns an `IntentDecision`:

- `intent`: `IntentCategory`
- `capability_id`: recommended capability ID or `None`
- `script_signal`: `ScriptSignal` (`script`, `language_hint`, `is_multilingual`, `caveat`)
- `heuristic_score`: deterministic score in `[0.0, 1.0]`
- `score_type`: always `"heuristic_rule_score"` (not a calibrated probability)
- `confidence_label`: `"high"` | `"medium"` | `"low"` | `"none"`
- `abstained`: `bool`
- `abstention_reason`: human-readable reason when abstained
- `requires_authorization`: `bool`
- `needs_clarification`: `bool`
- `safe_to_execute`: `bool` (always `False` when abstained)
- `fallback_capability_id`: optional safe fallback (`None` when abstaining for unresolved authorization)
- `evidence`: tuple of matched rule labels & script hint
- `candidates`: ranked `IntentCandidate` tuple

**Abstention triggers:**
1. Non-string, empty, or oversized (`> 4096` chars) input.
2. No rule match (`UNKNOWN`) or score below `MIN_DECISION_SCORE` (`0.35`).
3. Ambiguous top-2 tie or margin `< AMBIGUITY_MARGIN_THRESHOLD` (`0.15`).
4. Capability missing or marked `available=False`.
5. Sensitive category with `authorization_granted=False`.

---

## 5. Language & Script Caveat

`detect_script_signal()` detects Unicode scripts (`latin`, `telugu`, `devanagari`, `japanese`, `cjk`, `unknown`) and reuses Tom's existing `detect_script_language()` for non-Latin hints.

- **Pure Latin text** returns `language_hint="unknown"` because Latin script spans dozens of languages.
- **No translation** is performed in Phase 2.

---

## 6. Security & Privacy Boundaries

- Input is bounded (`MAX_REQUEST_CHARS = 4096`) and redacted via `CredentialStripper` + path masking (`/home/...`, `/Users/...`) before rule matching.
- Sensitive categories (`authorized_security_testing`, `desktop_control`, `smart_environment`, `file_document_analysis`, `navigation`, `voice_speech`) always abstain with `safe_to_execute=False` and `fallback_capability_id=None` unless `authorization_granted=True`.
- Even when `safe_to_execute=True`, callers must still pass execution through Tom's existing `PermissionManager`, `CapabilityPolicy`, and validation gates.

---

## 7. Measured Performance (Actual Laptop)

Measured on **Dell Latitude 3400** (`Intel Core i5-8265U`, 8 cores, `7.6 GiB RAM`, `Intel UHD 620`, Parrot Security 7.5, Python `3.13.5`) across `n = 1,000` calls (100 iterations × 10 diverse prompts including Telugu/English mixed text):

- **Median (p50) warm `route()` latency:** `132.1 µs` (`0.13 ms`)
- **p95 warm `route()` latency:** `190.8 µs` (`0.19 ms`)
- **Peak traced Python memory:** `109.5 KiB` (`current: 107.8 KiB`)
- **Model downloads / network calls:** `0`
- **Cold-import note:** Importing via `openjarvis.orchestration.intent_intelligence` currently incurs ~2.2 s cold import overhead because pre-existing `src/openjarvis/orchestration/__init__.py` eagerly imports specialist agents. `intent_intelligence.py` itself has zero third-party or `openjarvis.speech` imports (the 4-script map is inlined to avoid triggering eager `src/openjarvis/speech/__init__.py` backend imports).

---

## 8. CLI Usage

```bash
# Test a routing recommendation without executing anything
jarvis intent route "Create a task to review docs"
jarvis intent route "Run a penetration test" --json

# List supported intent categories and availability
jarvis intent categories
jarvis intent categories --json
```

---

## 9. Limitations & Future Extensions

- Deterministic rules will not generalize to arbitrary paraphrases or subtle multi-intent queries like a trained classifier.
- Script detection cannot distinguish languages sharing the Latin script.
- Wiring `TomIntentRouter` as an optional pre-stage in Tom's main orchestrator loop and adding non-English keyword rules are left for future iterations.
