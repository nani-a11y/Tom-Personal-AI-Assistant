# Phase 3 — Tom Cybersecurity Intelligence

## 1. Overview

**Tom Cybersecurity Intelligence** (`src/openjarvis/security/cyber_intelligence.py`, `src/openjarvis/cli/cyber_cmd.py`) is Tom's lightweight, native, read-only defensive cybersecurity analysis, planning, and education foundation.

- **Pure stdlib + internal `openjarvis.security` helpers** (zero new dependencies, zero containers, zero model downloads, zero network calls).
- **Active execution is strictly disabled** behind `AuthorizedTestingAdapter` until the user explicitly reviews and approves an external backend.
- **No external security platforms are installed, imported, vendored, or bundled.**

---

## 2. Comparative Architecture Review (Pinned Upstream Commits)

| Dimension | PentestAgent (`534b577e`) | Decepticon (`98eac77b`) | Strix (`1435efc2`) |
| :--- | :--- | :--- | :--- |
| **Upstream URL** | `GH05TCREW/pentestagent` | `BitterSecurity/Decepticon` | `usestrix/strix` |
| **Pinned Commit** | `534b577efe27fb4cb379ed19e43926ddf486c154` | `98eac77b8fcc096574035a9fce7a84f7c6d3385e` | `1435efc26a73d0fcf7f8f2e572c610980716d71d` |
| **Primary Purpose** | Black-box pentesting / bug bounty TUI & playbooks | Multi-service autonomous red-team kill-chain platform | Agentic app/API dynamic security testing & CI gates |
| **Architecture** | Single-shot / ReAct / multi-agent crew + `ShadowGraph` | Two-network Docker Compose: LangGraph + Kali + LiteLLM + Postgres + Neo4j | Multi-agent dynamic validation + browser/HTTP proxy + SARIF 2.1.0 |
| **Useful Capabilities** | Interactive assist mode, structured playbooks, MCP bridge | Strict management/sandbox network separation concept | SARIF 2.1.0 reporting, diff-scoped CI checks, evidence-first validation |
| **Dependencies** | LiteLLM, Textual, Playwright, NetworkX, optional FAISS/Kali | Docker Compose, LangGraph, LiteLLM, PostgreSQL, Neo4j, Kali image | Docker daemon, LLM API keys, sandbox container images |
| **Resource Demand** | Moderate–High (Chromium + Kali + optional RAG) | Very High (5 persistent services + graph DB + Kali) | High during scans (Docker + browser + proxy) |
| **Local Operation** | Custom OpenAI/Anthropic-compatible base URL | Requires multi-service local Docker + LLM keys | Requires Docker + LLM API key |
| **Security Posture** | Container isolation optional; offensive tools present | Two-network design, high operational/attack-surface complexity | Docker sandboxed; dynamic PoC execution still consequential |
| **Extensibility** | Playbooks + MCP servers | LangGraph nodes + Skillogy Neo4j catalog | CLI/CI flags + agent tools |
| **License** | **MIT** | **Apache-2.0** | **Apache-2.0** |
| **Tom Decision** | **Reject embedding**; adopt playbook/assist concepts natively | **Reject** for 8 GiB personal laptop | **Best future optional dev-time CI backend** (approval required); adopt SARIF 2.1.0 natively today |

---

## 3. Native Architecture & Data Schemas

Implemented in `src/openjarvis/security/cyber_intelligence.py`:

- **`CyberReportAnalyzer`:** Read-only JSON parser for **SARIF 2.1.0**, **Bandit JSON**, and **generic findings JSON** (`MAX_REPORT_BYTES = 2 MiB`, `MAX_FINDINGS = 500`, `MAX_FIELD_CHARS = 2048`).
  - Normalizes severities (`critical`, `high`, `medium`, `low`, `info`, `unknown`) without inflating uncertain values.
  - Deduplicates findings via SHA-256 fingerprint (`rule_id + title + asset`).
  - Flags missing evidence and sets `validation_status` honestly to `inferred_from_report` or `needs_evidence` (never claims dynamic validation).
  - Extracts `CVE-YYYY-NNNN` and `CWE-NNN` identifiers.
- **`AssessmentScope` & `plan_defensive_assessment()`:** Fail-closed scope model requiring named targets, ownership/authorization evidence, and bounded `time_window_minutes` (`1..1440`). Always emits `execution_enabled=False`.
- **`AuthorizedTestingAdapter`:** Abstract future adapter stub whose `execute_authorized_action()` always raises `CyberExecutionDisabledError` in Phase 3.
- **`explain_security_concept()` / `list_security_concepts()`:** Offline defensive lookup (`sql_injection`, `xss`, `ssrf`, `prompt_injection`, `sarif`, `least_privilege`, `cve`, `ctf_lab`).

---

## 4. Security & Privacy Boundaries

- Every untrusted report field passes through fail-closed `BoundaryGuard(mode="redact", enabled=True, require_scanners=True)`, `CredentialStripper`, local path masking (`/home/...`, `/Users/...` → `<user_home>`), delimiter neutralization (`sanitize_untrusted_content`), and redaction **before** truncation; `evidence_framed` is additionally wrapped in `<untrusted_content source="cyber_report" type="finding_evidence">`.
- `jarvis cyber analyze` opens files via `O_RDONLY | O_NOFOLLOW`, verifies `stat.S_ISREG`, and performs a bounded read (`<= 2 MiB`).
- Zero shell execution, zero network access, zero live scanning, zero exploitation, zero credential forwarding.
- Integrates cleanly with `TomIntentRouter` (`cybersecurity_analysis` safe; `authorized_security_testing` abstains pending explicit authorization).

---

## 5. CLI Usage

```bash
jarvis cyber status
jarvis cyber explain ssrf
jarvis cyber analyze path/to/report.sarif --json
jarvis cyber plan --target lab.local --ownership "personal CTF VM"
```

---

## 6. Measured Performance (Actual Laptop)

Measured on **Dell Latitude 3400** (`Intel Core i5-8265U`, 8 cores, `7.6 GiB RAM`, `Intel UHD 620`, Parrot Security 7.5, Python `3.13.5`):
- **Cold import (`openjarvis.security.cyber_intelligence`):** `120.7 ms` (91 modules, zero heavy frameworks)
- **Warm 10-finding SARIF analysis (`n = 100`):** `p50 = 6.67 ms`, `p95 = 7.03 ms`
- **Peak traced Python memory:** `26.3 KiB` (`current: 10.7 KiB`)

---

## 7. Deferred Work & Mandatory Approval Gate

The following items are intentionally **NOT implemented** in Phase 3 and require explicit user approval before any future adoption:

1. Adopting **Strix** (or any external scanner) as an optional Docker-based dev-time CI backend.
2. Installing Kali toolchains, Playwright, Neo4j, PostgreSQL, or Docker sandboxes.
3. Enabling any active target scanning, dynamic PoC validation, or autonomous testing execution.
