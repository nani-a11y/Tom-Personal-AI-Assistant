# Tom Personal AI Assistant — Post-Roadmap Integration & Production-Readiness Audit

- **Date:** 2026-12-27
- **Repository:** `nani-a11y/Tom-Personal-AI-Assistant`
- **Audit Branch:** `audit/post-roadmap-production-readiness`
- **Baseline Commit:** `3385e0542dda9eb8b3c2421565112abc6722ed82` (PR #36 merge commit — Phase 11)
- **Protected Deliverables:**
  - Runtime MCP contract: **9 tools unchanged** (`src/openjarvis/mcp/` untouched)
  - Agensi v1.0 skill package: **3-tool contract unchanged** (`distribution/agensi-skill/` and `dist/tom-personal-ai-assistant-skill.zip` SHA-256 `efdae2b6c7e4f1865f4a54a8fbd4091dbacf571676ef37a0814df6a082b31743`)
  - Dependencies / lockfile: `pyproject.toml` and `uv.lock` untouched (`uv lock --check` passed)

---

## 1. Executive Summary

Five parallel, independent, read-only Swarm reviews audited the completed 11-phase Tom foundation across **security & privacy**, **architecture & integration**, **reliability & performance**, **installation & platform compatibility**, and **testing, dependencies & documentation**.

- **Zero `CRITICAL` defects** were found.
- **No circular imports, import-time crashes, silent cloud fallbacks, or Agensi coupling** exist across all 21 major packages.
- All verified **HIGH** code/doc defects and bounded **MEDIUM** defects were remediated with regression tests in this audit PR.
- CI SAST hardening (`security-sast.yml` advisory-only gates), `pyproject.toml` extra consolidation, and cold-CLI import optimization (`digest_cmd` → `openai`) are intentionally **deferred** and tracked below to avoid unrelated lockfile churn or unexpected CI disruption.

---

## 2. Independent Swarm Review Results (Pre-Remediation)

| Reviewer | Domain | Verdict | Summary |
| :--- | :--- | :---: | :--- |
| Reviewer 1 | Security, Privacy & Threat Model | `FAIL` | 1 HIGH, 3 MEDIUM, 3 LOW (HIGH & all 3 MEDIUM fixed; LOW `tom_memory` read-only open & `shell_exec` buffering deferred) |
| Reviewer 2 | Architecture & Cross-Module Integration | `PASS` | 0 CRITICAL/HIGH, 2 MEDIUM, 4 LOW (local-only update-check bypass fixed; remaining items documented) |
| Reviewer 3 | Reliability, Concurrency & Performance | `FAIL` | 1 HIGH, 4 MEDIUM, 4 LOW (Pillow import crash, subprocess timeouts, `KnowledgeStore` hygiene, `get_tom_memory` leak, bounded `_seen_fingerprints` fixed) |
| Reviewer 4 | Installation, Platform Compatibility & UX | `FAIL` | 2 HIGH, 3 MEDIUM, 2 LOW (Pillow import crash, `[MOCK]` labeling, Wayland screenshot honesty, Linux V4L2 guard, Python `<3.14` check fixed) |
| Reviewer 5 | Testing, Dependency Integrity & Documentation | `FAIL` | 2 HIGH, 3 MEDIUM, 3 LOW (`mcp-interface-spec.md`, Phase 11 CLI tests, and `README.md` fixed; `security-sast.yml` & `pyproject.toml` cleanup deferred) |

---

## 3. Capability Status Matrix

| Capability | Status | Notes |
| :--- | :--- | :--- |
| Core orchestration, local Ollama serving | **Implemented** | Loopback-only in MCP/vision paths; `trust_env=False` enforced |
| Memory (`TomMemory`, `SQLiteMemory`) & Knowledge (`KnowledgeStore`) | **Implemented** | Pure-Python SQLite FTS5 fallback; offline BM25 retrieval |
| Runtime MCP Server (9 tools) | **Implemented** | Isolated `"mcp"` principal, `default_deny=True`, STDIO transport |
| Agensi v1.0 Skill Package (3 tools) | **Implemented (Frozen v1.0)** | Separate shipped distribution; intentionally unchanged |
| Personal Notes & Personal Tasks (`personal_tasks.db`) | **Implemented** | Atomic `O_NOFOLLOW`/`0600` notes; tasks isolated from `scheduler.db` |
| Vision & OCR (`openjarvis.vision`) | **Foundation** | Local Ollama multimodal + optional Tesseract OCR; Pillow now gracefully optional |
| Desktop Control (`openjarvis.desktop`) | **Foundation** | Permission-gated Linux foundation; live Wayland/macOS/Windows backends deferred |
| Smart Environment (`openjarvis.environment`) | **Foundation** | Authorization gate + Home Assistant provider + mock provider (now labeled `[MOCK]`) |
| Offline Navigation (`openjarvis.navigation`) | **Foundation** | Fail-closed when no offline dataset configured; real routing datasets deferred |
| Predictive Assistance (`openjarvis.proactive`) | **Foundation** | Deterministic stdlib rules, read-only, opt-in memory, non-autonomous |
| Autonomous background physical/security actions | **Deferred / Prohibited** | Explicitly disabled (`autonomous_execution_enabled=False`) |

---

## 4. Findings Remediated in This Audit

| Severity | Area | File(s) | Fix Applied |
| :--- | :--- | :--- | :--- |
| **HIGH** | Location auth bypass | `src/openjarvis/navigation/permissions.py` | `LocationAuthorizationGate.is_location_authorized()` now fails closed without `PermissionManager` and calls `verify_and_consume_token()` for HMAC signature, expiry, and replay protection. |
| **HIGH** | Undeclared hard `Pillow` import | `src/openjarvis/vision/processor.py`, `src/openjarvis/vision/ocr.py` | Guarded `PIL` imports so `openjarvis.vision` imports cleanly when Pillow is absent and raises clear errors mentioning Pillow when image decoding is invoked. |
| **HIGH** | Misleading mock smart-home output | `src/openjarvis/cli/environment_cmd.py` | Clearly labels `mock_provider` and simulated devices with `[MOCK]` in both text and JSON outputs, plus an actionable env var hint. |
| **HIGH** | Incomplete 9-tool MCP spec | `docs/developer/mcp-interface-spec.md` | Updated spec to cover all 9 runtime MCP tools (`tom_status` through `tom_complete_task`), added `truncated` to `tom_search_memory`, and preserved the Agensi v1.0 3-tool boundary note. |
| **MEDIUM** | Server auth env fallback bypass | `src/openjarvis/server/app.py` | `create_app()` now enables `AuthMiddleware` when either the `api_key` argument or `OPENJARVIS_API_KEY` env var is set. |
| **MEDIUM** | Home Assistant SSRF & proxy risk | `src/openjarvis/environment/providers/home_assistant.py` | Rejected link-local addresses (`169.254.0.0/16`, `fe80::/10`) and bypassed ambient HTTP(S) proxies via `ProxyHandler({})` while preserving TLS verification. |
| **MEDIUM** | ApprovalStore redaction & fail-closed lookup | `src/openjarvis/desktop/permissions.py`, `src/openjarvis/environment/permissions.py` | Redacted stored `description` (both gates) and `parameters` (`environment`) via `CredentialStripper`; failed closed when a token's `action_id` is absent from `ApprovalStore`. |
| **MEDIUM** | Missing subprocess timeouts | `src/openjarvis/desktop/service.py` | Added explicit `timeout=10` to all `desktop-file-validate`, `systemd-analyze`, and `systemctl --user` `subprocess.run()` calls. |
| **MEDIUM** | `KnowledgeStore` error hygiene | `src/openjarvis/connectors/store.py` | Closed `self._conn` if `_setup()` fails, added `rollback()` on error in `store()`/`delete()`, and handled corrupt metadata JSON gracefully in `retrieve()`. |
| **MEDIUM** | Singleton connection leak | `src/openjarvis/memory/tom_memory.py` | Closed the previous `_GLOBAL_MEMORY` instance before replacing it in `get_tom_memory(db_path=...)`. |
| **MEDIUM** | Outbound PyPI check on local CLI commands | `src/openjarvis/cli/__init__.py` | Added `vision`, `desktop`, `environment`, `navigation`, and `proactive` to `_LOCAL_ONLY_COMMANDS` in `_should_skip_update_check`. |
| **MEDIUM** | Wayland screenshot overstatement | `src/openjarvis/vision/service.py` | Stops reporting `screenshot_backend_available=True` on Wayland-only sessions without `DISPLAY`, and surfaces an explanatory diagnostic. |
| **MEDIUM** | Missing Linux V4L2 guard | `src/openjarvis/vision/camera_capture.py` | Explicitly rejects non-Linux `sys.platform` values in `validate_camera_device()`. |
| **MEDIUM** | Python upper-bound mismatch | `src/openjarvis/cli/doctor_cmd.py` | Warns on Python `>= 3.14` to match `pyproject.toml` (`requires-python = ">=3.10,<3.14"`). |
| **MEDIUM** | Phase 11 CLI test gaps | `tests/cli/test_phase11_cli.py` | Added `proactive suggestions [--json]` and interactive `environment action` cancellation tests. |
| **LOW** | Unbounded dedupe set | `src/openjarvis/proactive/service.py` | Replaced unbounded `set` with a bounded FIFO `dict` (`_max_seen_fingerprints = 2048`). |
| **LOW** | Top-level README overstatement | `README.md` | Clarified desktop automation as **Foundation / Implemented** (live Wayland/macOS/Windows backends deferred). |

---

## 5. Measured Baseline Performance (~8 GB RAM, CPU-Only Linux)

Measured cold CLI timings prior to remediation (single-shot `.venv/bin/jarvis ...`):
- `jarvis --help`: **3.93s**
- `jarvis environment status`: **4.44s**
- `jarvis navigation status`: **4.20s**
- `jarvis proactive status`: **4.36s**
- `jarvis vision status`: **5.21s**
- `jarvis desktop status`: **4.80s**

Root cause identified via `python -X importtime`: `openjarvis.cli.digest_cmd` eagerly imports `openjarvis.agents.hybrid` → `openai` (~2.64s of the 3.78s CLI import time). Heavy optional deps (`numpy`, `PIL`, `cv2`, `vision`, `desktop`, `environment`, `navigation`, `proactive`, `mcp` SDK, `openjarvis.mcp.tom_server`) are **not** eagerly imported.

---

## 6. Deferred Items & Prioritized Future Improvements

1. **HIGH — CI SAST & SCA Enforcement (`.github/workflows/security-sast.yml`):** Pin Semgrep container image digest, remove `continue-on-error: true` on Semgrep, and fail CI on actionable `pip-audit` advisories after triaging any existing baseline CVEs.
2. **MEDIUM — CLI Cold-Start Latency (`src/openjarvis/cli/digest_cmd.py`):** Defer `agents.digest_store` / `agents.hybrid` / `openai` imports inside command handlers to cut cold `jarvis` startup by ~2.5s.
3. **MEDIUM — Dependency & Extra Hygiene (`pyproject.toml` + `uv.lock`):** Add an explicit `[project.optional-dependencies].vision` extra (declaring `pillow`), remove deprecated `pynvml`, and deduplicate overlapping core/extra declarations.
4. **MEDIUM — Lazy `openjarvis.tools.mcp_adapter` import:** Defer loading `openjarvis.mcp.{client,protocol,server,transport}` when importing `openjarvis.tools`.
5. **LOW — Strict Read-Only `TomMemory` Option (`src/openjarvis/memory/tom_memory.py`):** Support `mode=ro` + `PRAGMA query_only=ON` so `tom_search_memory` never creates/mutates DB files on disk.
6. **LOW — Bounded `shell_exec.py` Output Reading & `OllamaEngine` Default:** Switch `shell_exec.py` from `proc.communicate()` to bounded streaming reads; consider defaulting core `OllamaEngine(trust_env=False)`.
7. **LOW — Unify `SQLiteMemory` / `SchedulerStore` / `TomTaskManager` Lifecycle:** Add `__enter__`/`__exit__`, consistent `busy_timeout`, and `threading.Lock` where instances may be shared across threads.
8. **LOW — Live Backends (separate future projects):** Verified Wayland `xdg-desktop-portal` capture, real local smart-home setups, and real-world offline routing datasets.

---

## 7. Verification Evidence

- **Focused Audit Regression Tests:** `tests/security/test_post_roadmap_audit_fixes.py` + `tests/cli/test_phase11_cli.py` → `28 passed in 3.53s`.
- **Full Applicable Regression Suite:** `2,836 passed, 2 skipped, 38 subtests passed` (`tests/security/`, `tests/mcp/`, `tests/distribution/`, `tests/proactive/`, `tests/environment/`, `tests/navigation/`, `tests/vision/`, `tests/desktop/`, `tests/cli/test_phase11_cli.py`, `tests/cli/test_cli.py`, `tests/cli/test_desktop_cmd.py`, `tests/cli/test_vision_cmd.py`, `tests/connectors/`, `tests/server/`). Four live-credential connector tests in `tests/connectors/test_new_connectors_live.py` (`Oura`, `Strava`, `Spotify`, `GoogleTasks`) failed due to missing local API tokens in the temp test home. The 3 tests that previously passed forged/unregistered tokens (`test_navigation_agent.py`, `test_navigation_service.py`, `test_stage10_7_validation.py`) were updated to use genuine `PermissionManager`-signed / registered tokens (and `LocationAuthorizationGate.is_location_authorized(..., consume=False)` was refined so pre-checks verify cryptographically without prematurely consuming the single-use token before `require_location_authorization()`). Post-update re-verification: `tests/navigation/`, `tests/desktop/test_stage10_7_validation.py`, `tests/security/test_post_roadmap_audit_fixes.py` → `118 passed in 5.67s`.
- **Ruff CI Gate:** `scripts/run_ruff_ci.py` passed.
- **Lockfile:** `uv lock --check` exited `0` (`Resolved 454 packages`).
- **Agensi v1.0 ZIP:** SHA-256 verified `efdae2b6c7e4f1865f4a54a8fbd4091dbacf571676ef37a0814df6a082b31743`.
- **Runtime MCP Tool Count:** Verified via `tools/list` handler = **9 tools** (`tom_ask`, `tom_complete_task`, `tom_create_note`, `tom_create_task`, `tom_list_tasks`, `tom_retrieve_knowledge`, `tom_search_memory`, `tom_status`, `tom_update_task`).
